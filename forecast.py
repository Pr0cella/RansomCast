# -*- coding: utf-8 -*-
"""
ClusterCast forecast entry point.

Reads weekly counts per Bundesland x sector ("targets"), either from a weekly
panel CSV (complete target list, missing weeks marked) or from an incident list,
backtests the model presets (model.py, evaluate.py), selects parameters for the
configured preset and writes:

    output/predictions.md, predictions.json   forecast per target with risk bands
    output/calibration.md, calibration.json   backtest metrics and reliability diagnostics
    output/calibration_assets/                 per-model bins, reliability plots, segment breakdown

Run from the repository root:
    python forecast.py --data demo-data/scenarios/canonical/weekly_panel.csv
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil

import numpy as np
import pandas as pd

from model import PRESETS, WINDOWS, forecast_intensity, horizon_probability, prob_at_least_one
from evaluate import (_slug, backtest_presets, format_skill, format_table, select_params, summary_rows,
                      write_diagnostics)

# risk band thresholds on the average weekly probability (examples; adjust to context)
MIN_AVG_WEEKLY_PROBABILITY = 0.005
PROBABILITY_BANDS = {
    'Very High': 0.10,
    'High': 0.05,
    'Medium': 0.02,
    'Low': 0.005,
}

# dash-like characters normalized to '-': U+2010-2014, U+2212, U+0096, U+00AD
_DASHES = re.compile('[' + ''.join(map(chr, (0x2010, 0x2011, 0x2012, 0x2013, 0x2014, 0x2212, 0x96, 0xAD))) + ']')
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


# --- data ------------------------------------------------------------------

PANEL_COLUMNS = ('Bundesland', 'Sector', 'week_start', 'observed_count')
INCIDENT_COLUMNS = ('Bundesland', 'Sector', 'Discovered Date')


def find_data_file(preferred: str | None = None) -> str | None:
    """Resolve the data CSV: `preferred` (relative paths against the working directory),
    then the INCIDENTS_CSV environment variable, then data/weekly_panel.csv and data/incidents.csv
    next to this script.
    """
    candidates = [preferred, os.environ.get('INCIDENTS_CSV'),
                  os.path.join(_SCRIPT_DIR, 'data', 'weekly_panel.csv'),
                  os.path.join(_SCRIPT_DIR, 'data', 'incidents.csv')]
    for path in candidates:
        if path and os.path.isfile(path):
            return os.path.abspath(path)
    return None


def _read_csv(path: str) -> pd.DataFrame:
    try:
        return pd.read_csv(path, encoding='utf-8')
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding='latin-1')


def load_latest_data(data_file: str | None = None) -> pd.DataFrame | None:
    """Read an incident list (one row per incident) and add a `week` column (Monday of the week)."""
    path = find_data_file(preferred=data_file)
    if not path:
        print("[ERROR] No data file found. Pass --data, set INCIDENTS_CSV or place a CSV in data/.")
        return None
    print(f"Loading data from: {path}")
    try:
        df = _read_csv(path)
        missing = [c for c in INCIDENT_COLUMNS if c not in df.columns]
        if missing:
            print(f"[ERROR] Data file is missing required columns: {missing}")
            return None
        df['Discovered Date'] = pd.to_datetime(df['Discovered Date'])
        df['week'] = df['Discovered Date'].dt.to_period('W').dt.start_time
        return df
    except Exception as e:
        print(f"[ERROR] Error loading data file: {e}")
        return None


def _normalize_text(value) -> str:
    text = _DASHES.sub('-', str(value))
    return re.sub(r"\s+", " ", text).strip()


def _target_labels(df: pd.DataFrame) -> pd.Series:
    sector = df['Sector'].fillna('other').map(_normalize_text).str.lower()
    bundesland = df['Bundesland'].fillna('unknown').map(_normalize_text)
    return bundesland + ' | ' + sector


def load_panel(path: str) -> pd.DataFrame:
    """Weekly panel CSV -> weeks x targets. Empty `observed_count` or status `missing` -> nan.

    The panel must contain every target in every week once, on consecutive Mondays.
    Status `partial` (incomplete count) is used as observed.
    """
    df = _read_csv(path)
    missing = [c for c in PANEL_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f'panel is missing columns: {missing}')
    df['target'] = _target_labels(df)
    df['week_start'] = pd.to_datetime(df['week_start'])
    counts = pd.to_numeric(df['observed_count'], errors='coerce')
    if 'observation_status' in df.columns:
        counts = counts.mask(df['observation_status'].eq('missing'))
    df['count'] = counts
    if df.duplicated(['week_start', 'target']).any():
        raise ValueError('panel has duplicate (week_start, target) rows')
    Y = df.pivot(index='week_start', columns='target', values='count').sort_index()
    calendar = pd.date_range(Y.index.min(), Y.index.max(), freq='7D')
    if len(calendar) != len(Y) or (Y.index != calendar).any():
        raise ValueError('panel weeks are not consecutive 7-day steps')
    if len(Y) * Y.shape[1] != len(df):
        raise ValueError('panel is not complete: every target needs one row per week')
    return Y.astype(float)


def prepare_data(data_file: str | None = None, required_history_weeks: int = 0, forecast_weeks: int = 0):
    """Weekly counts per target (weeks x targets; nan = missing week).

    A weekly panel CSV (columns Bundesland, Sector, week_start, observed_count)
    gives the complete target list and missing weeks. An incident list gives
    only targets with at least one incident; weeks without incidents are 0.
    Returns (Y_t, num_targets, total_weeks, index) or (None, None, None, None).
    """
    path = find_data_file(preferred=data_file)
    if path and set(PANEL_COLUMNS) <= set(pd.read_csv(path, nrows=0).columns):
        print(f"Loading weekly panel from: {path}")
        try:
            Y_t = load_panel(path)
        except ValueError as e:
            print(f"[ERROR] {e}")
            return None, None, None, None
    else:
        df = load_latest_data(path or data_file)
        if df is None:
            return None, None, None, None
        df['Target_V'] = _target_labels(df)
        counts = df.groupby(['week', 'Target_V']).size().unstack(fill_value=0)
        counts.index = pd.to_datetime(counts.index)
        calendar = pd.date_range(counts.index.min(), counts.index.max(), freq='7D')
        Y_t = counts.reindex(calendar, fill_value=0).astype(float)
    Y_t.index.name = 'week'
    Y_t.columns.name = None

    needed = required_history_weeks + forecast_weeks
    if len(Y_t) < needed:
        print(f"[WARNING] {len(Y_t)} weeks of data; {needed} recommended for the requested windows.")
    n_missing = int(Y_t.isna().sum().sum())
    print(f"Data prepared: {Y_t.shape[1]} targets, {len(Y_t)} weeks "
          f"({Y_t.index[0].date()} to {Y_t.index[-1].date()})" + (f", {n_missing} missing cells." if n_missing else "."))
    return Y_t, Y_t.shape[1], len(Y_t), Y_t.index


# --- forecast --------------------------------------------------------------

def run_forecast(Y_t: pd.DataFrame, model: str = 'unified', horizon: int = 13, select_weeks: int = 52) -> dict:
    """Select parameters for `model` on the last `select_weeks` weeks and forecast `horizon` weeks ahead."""
    params = select_params(Y_t, model, select_weeks)
    values = Y_t.to_numpy(dtype=float)
    weekly = prob_at_least_one(forecast_intensity(values, params, horizon))
    return {
        'model_config': model,
        'forecast_date': pd.Timestamp.now(),
        'forecast_start_week': Y_t.index[-1] + pd.Timedelta(weeks=1),
        'forecast_horizon_weeks': horizon,
        'forecast_probabilities': weekly,
        'average_weekly_probabilities': weekly.mean(axis=0),
        'horizon_probabilities': horizon_probability(values, params, horizon),
        'target_labels': list(Y_t.columns),
        'params': params.as_dict(),
        'select_weeks': select_weeks,
    }


# --- reports ---------------------------------------------------------------

def _md_cell(value) -> str:
    return str(value).replace('|', '\\|')


def dataframe_to_markdown(df: pd.DataFrame, columns=None) -> str:
    if columns:
        df = df[columns]
    cols = [_md_cell(c) for c in df.columns]
    out = "| " + " | ".join(cols) + " |\n| " + " | ".join(["---"] * len(cols)) + " |\n"
    for _, row in df.iterrows():
        out += "| " + " | ".join(_md_cell(v) for v in row.tolist()) + " |\n"
    return out


def assign_risk_band(probability: float, probability_bands: dict | None = None) -> str:
    bands = probability_bands or PROBABILITY_BANDS
    for band, threshold in sorted(bands.items(), key=lambda kv: kv[1], reverse=True):
        if probability >= threshold:
            return band
    return 'Very Low'


def _band_order(probability_bands: dict) -> list:
    return [b for b, _ in sorted(probability_bands.items(), key=lambda kv: kv[1], reverse=True)] + ['Very Low']


def _r(x, nd):
    return None if x is None else round(float(x), nd)


def _json_default(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    raise TypeError(f'not serializable: {type(obj)}')


def _write(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(text)


def _model_section(forecast: dict, min_p: float, bands: dict) -> dict:
    """Structured per-model content shared by the JSON and Markdown reports."""
    labels = forecast['target_labels']
    avg = pd.Series(forecast['average_weekly_probabilities'], index=labels)
    hor = pd.Series(forecast.get('horizon_probabilities', np.full(len(labels), np.nan)), index=labels)
    data = {
        'model_config': forecast['model_config'],
        'forecast_date': forecast['forecast_date'].strftime('%Y-%m-%d %H:%M:%S'),
        'forecast_start_week': forecast['forecast_start_week'].strftime('%Y-%m-%d'),
        'forecast_horizon_weeks': int(forecast['forecast_horizon_weeks']),
        'params': forecast.get('params') or {},
        'average_weekly_probabilities_per_target': {k: _r(v, 4) for k, v in avg.items()},
        'horizon_probability_per_target': {k: _r(v, 4) for k, v in hor.items()},
        'filtered_targets': [],
        'combined_risk_bundesland': [],
        'combined_risk_sector': [],
        'risk_band_summary': [],
    }
    keep = avg[avg >= min_p].sort_values(ascending=False)
    if keep.empty:
        return data
    df = pd.DataFrame({'Target': keep.index, 'Average Weekly Probability': keep.values,
                       'Horizon Probability': hor[keep.index].values})
    df['Bundesland'] = df['Target'].str.split(' | ', n=1, regex=False).str[0]
    df['Sector'] = df['Target'].str.split(' | ', n=1, regex=False).str[1]
    df['Risk Band'] = df['Average Weekly Probability'].apply(lambda p: assign_risk_band(p, bands))
    data['filtered_targets'] = [
        {'Target': r.Target, 'Average Weekly Probability': _r(r[1], 4), 'Horizon Probability': _r(r[2], 4),
         'Risk Band': r[5]}
        for r in df[['Target', 'Average Weekly Probability', 'Horizon Probability', 'Bundesland', 'Sector',
                     'Risk Band']].itertuples(index=False)
    ]
    for key, col in (('combined_risk_bundesland', 'Bundesland'), ('combined_risk_sector', 'Sector')):
        g = df.groupby(col)['Average Weekly Probability'].sum().sort_values(ascending=False)
        top = g.max()
        data[key] = [{col: k, 'Sum of Weekly Probabilities': _r(v, 3),
                      'Relative to Max (%)': _r(100.0 * v / top if top > 0 else 0.0, 2)} for k, v in g.items()]
    order = _band_order(bands)
    counts = df['Risk Band'].value_counts()
    data['risk_band_summary'] = [{'Risk Band': b, 'Number of Targets': int(counts[b])} for b in order if b in counts]
    return data


def generate_risk_report(forecast_results, min_avg_weekly_probability=MIN_AVG_WEEKLY_PROBABILITY,
                         probability_bands=None, output_format='markdown', output_file=None):
    """Predictions report (JSON or Markdown). Returns the content when output_file is None."""
    bands = probability_bands or PROBABILITY_BANDS
    content = {
        'report_timestamp': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
        'min_avg_weekly_probability_threshold': min_avg_weekly_probability,
        'probability_bands': bands,
        'model_forecasts': [_model_section(f, min_avg_weekly_probability, bands) for f in forecast_results],
    }
    if output_format == 'json':
        text = json.dumps(content, indent=2, default=_json_default)
    elif output_format == 'markdown':
        text = _predictions_markdown(content, min_avg_weekly_probability, bands)
    else:
        raise ValueError("output_format must be 'markdown' or 'json'")
    if output_file:
        _write(output_file, text)
        print(f"Report written: {output_file}")
        return None
    return content if output_format == 'json' else text


def _pct(x):
    return f"{float(x):.2%}"


def _predictions_markdown(content: dict, min_p: float, bands: dict) -> str:
    md = f"# ClusterCast forecast ({content['report_timestamp']})\n\n"
    md += ("Probability of at least one reported incident per Bundesland x sector, from a proof-of-concept model. "
           "See calibration.md for backtest results before using these numbers.\n\n")
    md += f"Targets below an average weekly probability of {min_p:.2%} are omitted.\n\n"
    md += "## Risk bands (average weekly probability)\n\n"
    rows = [{'Band': b, 'Threshold': f">= {t:.2%}"} for b, t in sorted(bands.items(), key=lambda kv: kv[1], reverse=True)]
    rows.append({'Band': 'Very Low', 'Threshold': f"< {min(bands.values()):.2%}"})
    md += dataframe_to_markdown(pd.DataFrame(rows))
    md += "\nThe thresholds are examples; adjust them to your context.\n\n"

    for m in content['model_forecasts']:
        p = m.get('params') or {}
        md += f"## Model: {m['model_config']}\n\n"
        md += (f"Horizon: {m['forecast_horizon_weeks']} weeks | Start: {m['forecast_start_week']} | "
               f"Params: window={p.get('window')}, n={p.get('n')}, alpha={p.get('alpha')}, kappa={p.get('kappa')}\n\n")
        if not m['filtered_targets']:
            md += f"No target reaches {min_p:.2%}.\n\n"
            continue
        t = pd.DataFrame(m['filtered_targets'])
        t['Average Weekly Probability'] = t['Average Weekly Probability'].map(_pct)
        t['Horizon Probability'] = t['Horizon Probability'].map(_pct)
        t = t.rename(columns={'Horizon Probability': f"P(>=1 in {m['forecast_horizon_weeks']} weeks)"})
        md += "### Targets\n\n" + dataframe_to_markdown(t) + "\n"
        for key, title in (('combined_risk_bundesland', 'Bundesland'), ('combined_risk_sector', 'Sector')):
            c = pd.DataFrame(m[key])
            c['Sum of Weekly Probabilities'] = c['Sum of Weekly Probabilities'].map(_pct)
            c['Relative to Max (%)'] = c['Relative to Max (%)'].map(lambda x: f"{float(x):.2f}%")
            md += f"### By {title} (listed targets only)\n\n" + dataframe_to_markdown(c) + "\n"
        md += ("The sum of weekly probabilities approximates the expected number of targets with an incident "
               "per week; it can exceed 100%.\n\n")
        md += "### Risk band counts\n\n" + dataframe_to_markdown(pd.DataFrame(m['risk_band_summary'])) + "\n"
    return md


def _load_summary(assets_dir: str):
    path = os.path.join(assets_dir, 'calibration_summary.json')
    if not os.path.isfile(path):
        return None
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return None


def generate_calibration_report(output_format: str = 'markdown', output_file: str | None = None,
                                assets_dir: str | None = None):
    """Backtest and reliability report built from the files in calibration_assets/."""
    assets_dir = assets_dir or os.path.join(_SCRIPT_DIR, 'output', 'calibration_assets')
    summary = _load_summary(assets_dir) or []
    base_dir = os.path.dirname(output_file) if output_file else _SCRIPT_DIR

    def rel(p):
        return os.path.relpath(p, start=base_dir).replace(os.sep, '/')

    content = {'report_timestamp': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
               'artifacts_dir': rel(assets_dir), 'summary': summary}
    if output_format == 'json':
        text = json.dumps(content, indent=2, default=_json_default)
    elif output_format == 'markdown':
        text = _calibration_markdown(content, summary, assets_dir, rel)
    else:
        raise ValueError("output_format must be 'markdown' or 'json'")
    if output_file:
        _write(output_file, text)
        print(f"Report written: {output_file}")
        return None
    return content if output_format == 'json' else text


def _calibration_markdown(content, summary, assets_dir, rel) -> str:
    md = f"# ClusterCast backtest and calibration diagnostics ({content['report_timestamp']})\n\n"
    if not summary:
        return md + "No backtest results available (not enough weeks of data, or diagnostics were skipped).\n"
    weeks = summary[0].get('test_window_weeks')
    md += (f"One-week-ahead forecasts over the last {weeks} weeks; parameters are re-selected every few weeks "
           "using only earlier weeks. Missing cells are excluded. Skill is the relative log-loss reduction "
           "against the `pooled` preset (one rate for all targets); the interval is a 95% paired block bootstrap "
           "over weeks and excludes parameter-selection uncertainty. Mean p / observed compares the average "
           "forecast with the observed event rate (calibration in the large).\n\n")
    rows = summary_rows_to_display(summary)
    md += "## Metrics\n\n" + dataframe_to_markdown(pd.DataFrame(rows)) + "\n"
    md += "## Reliability\n\n"
    md += ("Predictions are grouped into quantile bins; each point compares the mean predicted probability "
           "with the observed share of weeks with an incident (95% Wilson interval).\n\n")
    for r in summary:
        name = r['model_config']
        slug = _slug(name)
        md += f"### {name}\n\n"
        png = os.path.join(assets_dir, f'reliability_{slug}.png')
        if os.path.isfile(png):
            md += f"![Reliability {name}]({rel(png)})\n\n"
        bins_csv = os.path.join(assets_dir, f'bins_{slug}.csv')
        if os.path.isfile(bins_csv):
            b = pd.read_csv(bins_csv)
            for c in ('mean_pred', 'event_rate', 'event_rate_lo95', 'event_rate_hi95'):
                b[c] = b[c].map(lambda x: f"{float(x):.4f}")
            b = b.rename(columns={'bin_count': 'N', 'mean_pred': 'Mean p', 'event_rate': 'Obs rate',
                                  'event_rate_lo95': 'Obs lo95', 'event_rate_hi95': 'Obs hi95'})
            md += dataframe_to_markdown(b) + "\n"

    seg_csv = os.path.join(assets_dir, 'segment_breakdown.csv')
    if os.path.isfile(seg_csv):
        seg = pd.read_csv(seg_csv)
        md += "## Segments with the highest ECE (averaged over models)\n\n"
        for seg_type in ('Bundesland', 'Sector'):
            sub = seg[seg['segment_type'] == seg_type]
            if sub.empty:
                continue
            agg = sub.groupby('segment', as_index=False).agg(ece=('ece', 'mean'), brier=('brier', 'mean'),
                                                             events=('events', 'max'))
            worst = agg.nlargest(5, 'ece')
            worst['ece'] = worst['ece'].map(lambda x: f"{x:.4f}")
            worst['brier'] = worst['brier'].map(lambda x: f"{x:.4f}")
            md += f"### {seg_type}\n\n" + dataframe_to_markdown(
                worst.rename(columns={'segment': seg_type, 'ece': 'ECE', 'brier': 'Brier', 'events': 'Events'})) + "\n"
        md += f"Full table: [{rel(seg_csv)}]({rel(seg_csv)})\n"
    return md


def summary_rows_to_display(summary) -> list:
    out = []
    for r in summary:
        params = json.loads(r['final_params']) if isinstance(r.get('final_params'), str) else (r.get('final_params') or {})
        out.append({
            'Model': r['model_config'],
            'NLL': f"{r['nll']:.5f}",
            'Brier': f"{r['brier']:.5f}",
            'ECE': f"{r['ece']:.5f}",
            'Mean p / observed': f"{r['mean_p']:.4f} / {r['obs_rate']:.4f}",
            'Skill vs pooled [95% CI]': format_skill(r),
            'Last params': ', '.join(f"{k}={params[k]}" for k in ('window', 'n', 'alpha', 'kappa') if k in params),
        })
    return out


def _backup_existing_markdown(md_path: str) -> None:
    """Keep a timestamped copy of an existing Markdown report before overwriting it."""
    if os.path.isfile(md_path):
        base, ext = os.path.splitext(md_path)
        backup = f"{base}.manual.{pd.Timestamp.now().strftime('%Y%m%d-%H%M%S')}{ext}"
        try:
            shutil.copy2(md_path, backup)
            print(f"Backed up existing Markdown to: {backup}")
        except OSError as e:
            print(f"[WARNING] Failed to back up {md_path}: {e}")


# --- main ------------------------------------------------------------------

def _env_flag(name: str, default: bool = True) -> bool:
    return os.environ.get(name, 'true' if default else 'false').strip().lower() != 'false'


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description='Weekly incident forecast per Bundesland x sector.')
    ap.add_argument('--data', default=None, help='weekly panel or incidents CSV (default: INCIDENTS_CSV, then data/)')
    ap.add_argument('--model', default=os.environ.get('FORECAST_MODEL', 'unified'), choices=list(PRESETS))
    ap.add_argument('--horizon', type=int, default=int(os.environ.get('FORECAST_HORIZON', '13')))
    ap.add_argument('--test-weeks', type=int, default=52, help='weeks scored in the backtest')
    ap.add_argument('--select-weeks', type=int, default=52, help='weeks used to select parameters')
    ap.add_argument('--refit-every', type=int, default=4, help='weeks between parameter re-selection in the backtest')
    ap.add_argument('--output-dir', default=os.path.join(_SCRIPT_DIR, 'output'))
    ap.add_argument('--no-diagnostics', action='store_true', help='skip the backtest and calibration report')
    args = ap.parse_args(argv)

    export_md = _env_flag('EXPORT_MD')
    export_json = _env_flag('EXPORT_JSON')
    n_bins = int(os.environ.get('CALIBRATION_N_BINS', '20'))
    min_count = int(os.environ.get('CAL_MIN_COUNT_PER_BIN', '100'))
    out_dir = args.output_dir
    assets = os.path.join(out_dir, 'calibration_assets')

    Y_t, _, _, _ = prepare_data(args.data, args.select_weeks + max(WINDOWS), args.horizon)
    if Y_t is None:
        return 1

    if not args.no_diagnostics:
        try:
            results = backtest_presets(Y_t, list(PRESETS), args.test_weeks, args.select_weeks, args.refit_every)
            write_diagnostics(results, list(Y_t.columns), assets, n_bins=n_bins, min_count=min_count)
            print("\nBacktest (last %d weeks):\n%s" % (args.test_weeks, format_table(summary_rows(results))))
        except ValueError as e:
            print(f"[WARNING] Backtest skipped: {e}")

    try:
        forecast = run_forecast(Y_t, args.model, args.horizon, args.select_weeks)
    except ValueError as e:
        print(f"[ERROR] Forecast failed: {e}")
        return 1

    os.makedirs(out_dir, exist_ok=True)
    if export_json:
        generate_risk_report([forecast], output_format='json', output_file=os.path.join(out_dir, 'predictions.json'))
        generate_calibration_report('json', os.path.join(out_dir, 'calibration.json'), assets)
    if export_md:
        for name in ('predictions.md', 'calibration.md'):
            _backup_existing_markdown(os.path.join(out_dir, name))
        generate_risk_report([forecast], output_format='markdown', output_file=os.path.join(out_dir, 'predictions.md'))
        generate_calibration_report('markdown', os.path.join(out_dir, 'calibration.md'), assets)

    avg = pd.Series(forecast['average_weekly_probabilities'], index=forecast['target_labels'])
    print(f"\nModel: {args.model} | params: {forecast['params']}")
    print(f"Targets at or above {MIN_AVG_WEEKLY_PROBABILITY:.2%}: {int((avg >= MIN_AVG_WEEKLY_PROBABILITY).sum())}")
    for target, p in avg.sort_values(ascending=False).head(3).items():
        print(f"  {target}: {p:.2%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
