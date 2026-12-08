"""
Rolling-origin evaluation, parameter selection and reliability diagnostics.

All scoring is one week ahead: the forecast for week t uses only weeks before t,
and the outcome is whether week t had at least one incident. Missing cells
(nan counts) are excluded from every loss and metric.

Parameter selection is nested inside the backtest: at each refit point r the
parameters are chosen by mean log loss over the `select_weeks` weeks before r,
then used to forecast weeks r .. r + refit_every - 1.

Skill is the relative log-loss reduction against the `pooled` preset (one rate
for all targets). Its 95% interval comes from a paired moving-block bootstrap
over test weeks; it treats the forecasts as fixed and does not include the
uncertainty of parameter selection.

The engine works on a forecaster and a list of candidates (parameter sets). A
forecaster provides:

    proba(Y, cand, cache)  one-week-ahead P(>=1) for every week, shape (T+1, V);
                           row t uses only weeks before t; nan before min_history
    min_history(cand)      weeks of history needed before the first forecast
    describe(cand)         json-safe parameter dict for params_history and reports

`PresetForecaster` implements this for the presets of model.py. A cache dict
belongs to exactly one Y: the engine never passes a cache to a call with other
data, and forecasters keep data-dependent intermediate results only in it.

CLI (from the repository root):
    python evaluate.py --data demo-data/scenarios/canonical/weekly_panel.csv --export-md
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from model import PRESETS, Params, candidates, excitation_filter, prob_at_least_one, shrunk_rate

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
except Exception:  # plotting is optional
    plt = None

P_CLIP = 1e-15
REFERENCE = 'pooled'


# --- metrics (non-finite labels are ignored) --------------------------------

def _observed(y, p):
    y = np.asarray(y, dtype=float).ravel()
    p = np.asarray(p, dtype=float).ravel()
    keep = np.isfinite(y)
    return y[keep], p[keep]


def cell_log_loss(y, p) -> np.ndarray:
    """Bernoulli negative log-likelihood per cell; nan where y is nan."""
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), P_CLIP, 1 - P_CLIP)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def log_loss(y, p) -> float:
    """Mean Bernoulli negative log-likelihood per observed prediction."""
    y, p = _observed(y, p)
    return float(np.mean(cell_log_loss(y, p)))


def brier(y, p) -> float:
    y, p = _observed(y, p)
    return float(np.mean((p - y) ** 2))


def ece(y, p, n_bins: int = 10) -> float:
    """Expected calibration error with equal-width probability bins."""
    y, p = _observed(y, p)
    p = np.clip(p, 0.0, 1.0)
    idx = np.minimum((p * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        mask = idx == b
        if mask.any():
            total += mask.mean() * abs(p[mask].mean() - y[mask].mean())
    return float(total)


def wilson_ci(phat: float, n: int, z: float = 1.96):
    if n <= 0:
        return 0.0, 0.0
    denom = 1 + z * z / n
    center = (phat + z * z / (2 * n)) / denom
    margin = (z / denom) * math.sqrt((phat * (1 - phat) + z * z / (4 * n)) / n)
    return max(0.0, center - margin), min(1.0, center + margin)


def reliability_table(y, p, n_bins: int = 10, min_count: int = 100) -> pd.DataFrame:
    """Quantile bins of predicted probability; adjacent bins are joined until each holds at least `min_count` samples."""
    y, p = _observed(y, p)
    p = np.clip(p, 0.0, 1.0)
    N = len(p)
    cols = ['bin_count', 'mean_pred', 'event_rate', 'event_rate_lo95', 'event_rate_hi95']
    if N == 0:
        return pd.DataFrame(columns=cols)
    order = np.argsort(p, kind='stable')
    p, y = p[order], y[order]
    cuts = sorted(set([0] + [int(round(k * N / n_bins)) for k in range(1, n_bins)] + [N]))
    # accumulate quantile slices forward; a short remainder joins the last bin
    bins, start = [], 0
    for b in cuts[1:]:
        if b - start >= min_count:
            bins.append((start, b))
            start = b
    if start < N:
        bins = bins[:-1] + [(bins[-1][0], N)] if bins else [(0, N)]
    rows = []
    for a, b in bins:
        cnt = b - a
        rate = float(y[a:b].mean())
        lo, hi = wilson_ci(rate, cnt)
        rows.append({'bin_count': cnt, 'mean_pred': float(p[a:b].mean()), 'event_rate': rate,
                     'event_rate_lo95': lo, 'event_rate_hi95': hi})
    return pd.DataFrame(rows, columns=cols)


def labels_from_counts(Y) -> np.ndarray:
    """1 where the count is > 0, 0 where it is 0, nan where it is missing."""
    Y = np.asarray(Y, dtype=float)
    return np.where(np.isnan(Y), np.nan, (Y > 0).astype(float))


# --- selection and backtest ------------------------------------------------

class PresetForecaster:
    """Forecaster for model.Params candidates (the presets of model.py).

    Rates are cached per (window, kappa) and excitation filters per alpha, so
    a grid of candidates on the same data shares them.
    """

    @staticmethod
    def _values(Y, cache: dict) -> np.ndarray:
        if 'values' not in cache:
            cache['values'] = np.asarray(Y, dtype=float)
        return cache['values']

    def intensity(self, Y, cand: Params, cache: dict) -> np.ndarray:
        """Same values as model.one_step_intensity(Y, cand), using the cache."""
        values = self._values(Y, cache)
        key = ('rate', cand.window, cand.kappa)
        if key not in cache:
            cache[key] = shrunk_rate(values, cand.window, cand.kappa)
        lam = (1.0 - cand.n) * cache[key]  # new array; the cached one is not modified
        if cand.n > 0.0:
            fkey = ('filter', cand.alpha)
            if fkey not in cache:
                cache[fkey] = excitation_filter(values, cand.alpha)
            lam = lam + cand.beta * cache[fkey]
        lam[: cand.window] = np.nan
        return lam

    def proba(self, Y, cand: Params, cache: dict) -> np.ndarray:
        return prob_at_least_one(self.intensity(Y, cand, cache))

    def min_history(self, cand: Params) -> int:
        return int(cand.window)

    def describe(self, cand: Params) -> dict:
        return cand.as_dict()


def row_losses(Y, cands: Sequence, forecaster=None) -> np.ndarray:
    """Log loss summed over observed targets for every candidate and every week.

    Returns shape (len(cands), T). Weeks without enough history are nan. A nan
    forecast for an observed cell makes that week's loss nan. One cache is used
    for all candidates of this call.
    """
    forecaster = forecaster or PresetForecaster()
    values = np.asarray(Y, dtype=float)
    T, V = values.shape
    y = labels_from_counts(values)
    observed = np.isfinite(y)
    y0 = np.where(observed, y, 0.0)
    cache: dict = {}
    out = np.full((len(cands), T), np.nan)
    for i, c in enumerate(cands):
        p = forecaster.proba(Y, c, cache)[:T]
        with np.errstate(invalid='ignore'):
            loss = np.where(observed, cell_log_loss(y0, p), 0.0).sum(axis=1)
        loss[: forecaster.min_history(c)] = np.nan
        out[i] = loss
    return out


def select_index(losses: np.ndarray, start: int, stop: int) -> int:
    """Index of the candidate with the lowest mean loss over weeks [start, stop); candidates with gaps are skipped."""
    if start < 0 or stop <= start:
        raise ValueError('empty selection range')
    block = losses[:, start:stop]
    valid = ~np.isnan(block).any(axis=1)
    if not valid.any():
        raise ValueError('no candidate has enough history for the selection range')
    score = np.full(block.shape[0], np.inf)
    score[valid] = block[valid].mean(axis=1)
    return int(np.argmin(score))


@dataclass
class BacktestResult:
    name: str
    preds: np.ndarray            # (test_weeks, V)
    labels: np.ndarray           # (test_weeks, V), nan = missing
    weeks: List[pd.Timestamp]
    params_history: List[dict] = field(default_factory=list)
    select_weeks: int = 0

    @property
    def test_weeks(self) -> int:
        return int(self.preds.shape[0])

    def metrics(self) -> dict:
        y, p = _observed(self.labels, self.preds)
        return {'nll': log_loss(y, p), 'brier': brier(y, p), 'ece': ece(y, p),
                'mean_p': float(p.mean()), 'obs_rate': float(y.mean()), 'n_predictions': int(y.size)}


def backtest(Y: pd.DataFrame, cands: Sequence, name: str, test_weeks: int = 52,
             select_weeks: int = 52, refit_every: int = 4, losses: Optional[np.ndarray] = None,
             forecaster=None) -> BacktestResult:
    """Nested rolling-origin backtest over the last `test_weeks` weeks of Y.

    `losses` (from row_losses with the same forecaster and candidates) can be
    passed to avoid recomputing them.
    """
    forecaster = forecaster or PresetForecaster()
    values = Y.to_numpy(dtype=float)
    T = values.shape[0]
    start = T - test_weeks
    if test_weeks < 1 or refit_every < 1 or select_weeks < 1:
        raise ValueError('test_weeks, select_weeks and refit_every must be >= 1')
    min_history = min(forecaster.min_history(c) for c in cands)
    if start - select_weeks < min_history:
        raise ValueError(f'not enough weeks: have {T}, need at least '
                         f'{test_weeks + select_weeks + min_history}')
    if losses is None:
        losses = row_losses(Y, cands, forecaster)
    preds = np.empty((test_weeks, values.shape[1]))
    history = []
    cache: dict = {}  # same Y for the whole backtest
    proba_cache: Dict[int, np.ndarray] = {}
    for r in range(start, T, refit_every):
        idx = select_index(losses, r - select_weeks, r)
        if idx not in proba_cache:
            proba_cache[idx] = forecaster.proba(Y, cands[idx], cache)
        stop = min(r + refit_every, T)
        preds[r - start: stop - start] = proba_cache[idx][r:stop]
        history.append({'refit_week': str(Y.index[r].date()), **forecaster.describe(cands[idx])})
    return BacktestResult(name=name, preds=preds, labels=labels_from_counts(values[start:T]),
                          weeks=list(Y.index[start:T]), params_history=history, select_weeks=select_weeks)


def _backtest_entries(Y: pd.DataFrame, entries, test_weeks: int, select_weeks: int,
                      refit_every: int) -> Dict[str, BacktestResult]:
    """Backtest every entry (name -> (forecaster, cands)) in order.

    Entries with a plain PresetForecaster and preset candidates share one loss
    matrix computed over the unified grid; the presets are subsets of it.
    """
    shared = pos = None
    results = {}
    for name, (forecaster, cands) in entries.items():
        losses = None
        if type(forecaster) is PresetForecaster and all(isinstance(c, Params) for c in cands):
            if shared is None:
                unified = candidates('unified')
                pos = {c: i for i, c in enumerate(unified)}
                shared = row_losses(Y, unified, forecaster)
            if all(c in pos for c in cands):
                losses = shared[[pos[c] for c in cands]]
        results[name] = backtest(Y, cands, name, test_weeks, select_weeks, refit_every, losses, forecaster)
    return results


def backtest_presets(Y: pd.DataFrame, presets: Sequence[str] = tuple(PRESETS), test_weeks: int = 52,
                     select_weeks: int = 52, refit_every: int = 4) -> Dict[str, BacktestResult]:
    """Backtest each preset. Losses are computed once for the unified grid; presets are subsets of it."""
    forecaster = PresetForecaster()
    entries = {name: (forecaster, candidates(name)) for name in presets}
    return _backtest_entries(Y, entries, test_weeks, select_weeks, refit_every)


def backtest_models(Y: pd.DataFrame, entries, test_weeks: int = 52, select_weeks: int = 52,
                    refit_every: int = 4) -> Dict[str, BacktestResult]:
    """Backtest models given as an ordered mapping name -> (forecaster, candidates).

    The `pooled` preset is added first when missing, as the reference for skill scores.
    """
    entries = dict(entries)
    if REFERENCE not in entries:
        entries = {REFERENCE: (PresetForecaster(), candidates(REFERENCE)), **entries}
    return _backtest_entries(Y, entries, test_weeks, select_weeks, refit_every)


def select_candidate(Y, cands: Sequence, select_weeks: int = 52, forecaster=None):
    """Candidate with the lowest mean log loss over the last `select_weeks` weeks."""
    losses = row_losses(Y, cands, forecaster)
    T = losses.shape[1]
    return cands[select_index(losses, T - select_weeks, T)]


def select_params(Y: pd.DataFrame, preset: str, select_weeks: int = 52) -> Params:
    """Parameters with the lowest mean log loss over the last `select_weeks` weeks."""
    return select_candidate(Y, candidates(preset), select_weeks)


def skill_ci(model: BacktestResult, reference: BacktestResult, block: int = 4, n_boot: int = 2000,
             seed: int = 0, level: float = 0.95):
    """Skill (% log-loss reduction vs reference) with a paired moving-block bootstrap interval over weeks."""
    lm = np.nansum(cell_log_loss(model.labels, model.preds), axis=1)
    lr = np.nansum(cell_log_loss(reference.labels, reference.preds), axis=1)
    T = len(lm)
    point = 100.0 * (lr.sum() - lm.sum()) / lr.sum()
    rng = np.random.default_rng(seed)
    block = max(1, min(block, T))
    starts = np.arange(T - block + 1)
    n_blocks = int(math.ceil(T / block))
    stats = np.empty(n_boot)
    for b in range(n_boot):
        idx = (rng.choice(starts, n_blocks)[:, None] + np.arange(block)).ravel()[:T]
        stats[b] = 100.0 * (lr[idx].sum() - lm[idx].sum()) / lr[idx].sum()
    tail = (1.0 - level) / 2.0
    return float(point), float(np.quantile(stats, tail)), float(np.quantile(stats, 1.0 - tail))


def summary_rows(results: Dict[str, BacktestResult], block: int = 4, n_boot: int = 2000) -> List[dict]:
    """Per-model metrics with skill vs the pooled reference (positive = lower log loss than the reference)."""
    ref = results.get(REFERENCE)
    rows = []
    for name, res in results.items():
        m = res.metrics()
        skill = lo = hi = None
        if ref is not None:
            skill, lo, hi = skill_ci(res, ref, block=block, n_boot=n_boot)
        rows.append({'model_id': name, 'train_window': res.select_weeks, 'test_window': res.test_weeks,
                     'steps': res.test_weeks, 'ece': m['ece'], 'brier': m['brier'], 'nll': m['nll'],
                     'nll_reference': ref.metrics()['nll'] if ref is not None else None,
                     'skill_vs_reference_percent': skill, 'skill_ci_low': lo, 'skill_ci_high': hi,
                     'mean_p': m['mean_p'], 'obs_rate': m['obs_rate'], 'n_predictions': m['n_predictions'],
                     'final_params': json.dumps(res.params_history[-1] if res.params_history else {})})
    return rows


# --- diagnostics output ----------------------------------------------------

def _slug(name: str) -> str:
    return ''.join(ch if ch.isalnum() else '_' for ch in name.lower()).strip('_')


def save_reliability_plot(table: pd.DataFrame, out_path: str, title: str) -> bool:
    if plt is None or table.empty:
        return False
    x = table['mean_pred'].to_numpy()
    y = table['event_rate'].to_numpy()
    yerr = np.vstack([np.maximum(0, y - table['event_rate_lo95'].to_numpy()),
                      np.maximum(0, table['event_rate_hi95'].to_numpy() - y)])
    top = max(float(np.max(table['event_rate_hi95'])), float(np.max(x))) * 1.1 or 1.0
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, top], [0, top], 'k--', linewidth=1, label='Perfect calibration')
    counts = table['bin_count'].astype(int).tolist()
    same = len(set(counts)) == 1
    label = 'Observed (95% Wilson CI)' + (f', n={counts[0]} per bin' if same else '')
    ax.errorbar(x, y, yerr=yerr, fmt='o-', label=label)
    if not same:
        for xi, yi, n in zip(x, y, counts):
            ax.annotate(f'n={n}', (xi, yi), textcoords='offset points', xytext=(0, 6), ha='center', fontsize=8)
    ax.set_xlim(0, top)
    ax.set_ylim(0, top)
    ax.set_xlabel('Predicted probability')
    ax.set_ylabel('Observed event rate')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True


def write_diagnostics(results: Dict[str, BacktestResult], target_labels: Sequence[str], out_dir: str,
                      n_bins: int = 10, min_count: int = 100) -> str:
    """Write calibration_summary.json, bins_<model>.csv, reliability_<model>.png and segment_breakdown.csv."""
    os.makedirs(out_dir, exist_ok=True)
    summary = summary_rows(results)
    for row in summary:
        row['model_config'] = row['model_id']
        row['test_window_weeks'] = row['test_window']
        row['params_history'] = results[row['model_id']].params_history
    with open(os.path.join(out_dir, 'calibration_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)

    seg_rows = []
    parts = [str(t).split(' | ', 1) for t in target_labels]
    bl = np.array([p[0] for p in parts])
    sec = np.array([p[1] if len(p) > 1 else 'other' for p in parts])
    for name, res in results.items():
        table = reliability_table(res.labels, res.preds, n_bins=n_bins, min_count=min_count)
        table.to_csv(os.path.join(out_dir, f'bins_{_slug(name)}.csv'), index=False)
        save_reliability_plot(table, os.path.join(out_dir, f'reliability_{_slug(name)}.png'),
                              f'Reliability: {name} (last {res.test_weeks} weeks)')
        for seg_type, keys in (('Bundesland', bl), ('Sector', sec)):
            for seg in sorted(set(keys)):
                mask = keys == seg
                y, p = res.labels[:, mask], res.preds[:, mask]
                seg_rows.append({'model_config': name, 'segment_type': seg_type, 'segment': seg,
                                 'ece': ece(y, p), 'brier': brier(y, p), 'events': int(np.nansum(y)),
                                 'n_predictions': int(np.isfinite(y).sum())})
    pd.DataFrame(seg_rows).to_csv(os.path.join(out_dir, 'segment_breakdown.csv'), index=False)
    return out_dir


def export_results(rows: List[dict], out_dir: str, select_weeks: int, test_weeks: int,
                   export_csv: bool, export_md: bool) -> List[str]:
    """Write backtest_results_tw<select>_hw<test>_<timestamp>.(csv|md), readable by framework.compare_backtests."""
    os.makedirs(out_dir, exist_ok=True)
    base = f"backtest_results_tw{select_weeks}_hw{test_weeks}_{pd.Timestamp.now().strftime('%Y%m%d-%H%M%S')}"
    paths = []
    if export_csv:
        paths.append(os.path.join(out_dir, base + '.csv'))
        pd.DataFrame(rows).to_csv(paths[-1], index=False)
    if export_md:
        paths.append(os.path.join(out_dir, base + '.md'))
        with open(paths[-1], 'w', encoding='utf-8') as f:
            f.write(format_table(rows))
    return paths


def format_skill(row: dict) -> str:
    if row.get('skill_vs_reference_percent') is None:
        return 'n/a'
    return (f"{row['skill_vs_reference_percent']:+.2f}% "
            f"[{row['skill_ci_low']:+.2f}, {row['skill_ci_high']:+.2f}]")


_PARAM_ORDER = ('window', 'n', 'alpha', 'kappa')
_PARAM_HIDDEN = {'refit_week', 'beta'}  # run metadata; beta is derived from n and alpha


def format_params(params: dict) -> str:
    """'k=v, ...' for display: window, n, alpha, kappa first, then other parameters sorted by name."""
    keys = [k for k in _PARAM_ORDER if k in params]
    keys += sorted(k for k in params if k not in _PARAM_ORDER and k not in _PARAM_HIDDEN)
    return ', '.join(f"{k}={params[k]}" for k in keys)


def format_table(rows: List[dict]) -> str:
    head = ('| model | NLL | Brier | ECE | mean p / observed | skill vs pooled [95% CI] | final params |\n'
            '|---|---|---|---|---|---|---|\n')
    body = ''
    for r in rows:
        p = format_params(json.loads(r['final_params']))
        body += (f"| {r['model_id']} | {r['nll']:.5f} | {r['brier']:.5f} | {r['ece']:.5f} | "
                 f"{r['mean_p']:.4f} / {r['obs_rate']:.4f} | {format_skill(r)} | {p} |\n")
    return head + body


def main(argv=None) -> int:
    from forecast import prepare_data

    ap = argparse.ArgumentParser(description='Nested rolling-origin backtest of the model presets.')
    ap.add_argument('--data', default=None, help='incidents CSV or weekly panel CSV')
    ap.add_argument('--models', default=','.join(PRESETS), help='comma-separated presets')
    ap.add_argument('--test-weeks', type=int, default=52)
    ap.add_argument('--select-weeks', type=int, default=52)
    ap.add_argument('--refit-every', type=int, default=4)
    ap.add_argument('--out-dir', default='output')
    ap.add_argument('--export-csv', action='store_true')
    ap.add_argument('--export-md', action='store_true')
    args = ap.parse_args(argv)

    names = [m.strip() for m in args.models.split(',') if m.strip()]
    unknown = [m for m in names if m not in PRESETS]
    if unknown:
        print(f"[ERROR] unknown model(s): {unknown}; choose from {list(PRESETS)}")
        return 2
    if REFERENCE not in names:
        names.insert(0, REFERENCE)  # needed for skill scores

    Y, _, _, _ = prepare_data(args.data, args.test_weeks + args.select_weeks, 0)
    if Y is None:
        return 1
    results = backtest_presets(Y, names, args.test_weeks, args.select_weeks, args.refit_every)
    rows = summary_rows(results)
    print(format_table(rows))
    if args.export_csv or args.export_md:
        for p in export_results(rows, args.out_dir, args.select_weeks, args.test_weeks,
                                args.export_csv, args.export_md):
            print('written:', p)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
