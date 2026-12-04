"""
Unified self-exciting Poisson model for weekly incident counts per target.

A target is one Bundesland x sector combination. For target v and week t the
model uses only weeks before t:

    lambda_v(t) = mu_v(t) + H_v(t)
    H_v(t)      = alpha * H_v(t-1) + beta * Y_v(t-1)      (H starts at 0 at the first week)
    beta        = n * (1 - alpha)                          (n = branching ratio, 0 <= n < 1)
    mu_v(t)     = (1 - n) * m_v(t)
    m_v(t)      = (S_v + kappa * m0) / (w + kappa)

S_v is the incident count of target v over its observed weeks among the last
`window` weeks, w the number of those weeks (missing weeks are excluded),
m0 = sum(S) / sum(w) the pooled mean rate and kappa the strength of the
shrinkage towards m0, in weeks. Missing weeks contribute 0 to H.
With this parametrization the long-run mean intensity equals m_v, so the
excitation term does not inflate the average rate.

The probability of at least one incident in a week is 1 - exp(-lambda).

Presets are restrictions of the same model:
    pooled     n = 0, kappa = inf      (one rate for all targets; reference for skill scores)
    baseline   n = 0, kappa = 1        (shrunk historical rate, no excitation)
    contagion  kappa = inf             (pooled rate + excitation)
    hybrid     kappa = 0               (per-target rate + excitation)
    unified    all parameters searched
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Dict, List, Sequence

import numpy as np

# parameter grids searched during selection
WINDOWS: Sequence[int] = (8, 26, 52)
N_GRID: Sequence[float] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
ALPHA_GRID: Sequence[float] = (0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95)
KAPPA_GRID: Sequence[float] = (0.0, 1.0, 4.0, 13.0, 52.0, math.inf)

PRESETS: Dict[str, Dict[str, Sequence[float]]] = {
    'pooled': {'n': (0.0,), 'alpha': (0.0,), 'kappa': (math.inf,)},
    'baseline': {'n': (0.0,), 'alpha': (0.0,), 'kappa': (1.0,)},
    'contagion': {'n': N_GRID, 'alpha': ALPHA_GRID, 'kappa': (math.inf,)},
    'hybrid': {'n': N_GRID, 'alpha': ALPHA_GRID, 'kappa': (0.0,)},
    'unified': {'n': N_GRID, 'alpha': ALPHA_GRID, 'kappa': KAPPA_GRID},
}


@dataclass(frozen=True)
class Params:
    """Model parameters. See the module docstring for their meaning."""

    window: int = 26
    n: float = 0.0
    alpha: float = 0.0
    kappa: float = 1.0

    def __post_init__(self):
        if int(self.window) < 1:
            raise ValueError('window must be >= 1')
        if not 0.0 <= self.n < 1.0:
            raise ValueError('n must be in [0, 1)')
        if not 0.0 <= self.alpha < 1.0:
            raise ValueError('alpha must be in [0, 1)')
        if not self.kappa >= 0.0:
            raise ValueError('kappa must be >= 0 (inf allowed)')

    @property
    def beta(self) -> float:
        return self.n * (1.0 - self.alpha)

    def as_dict(self) -> dict:
        d = asdict(self)
        d['beta'] = round(self.beta, 6)
        d['kappa'] = 'inf' if math.isinf(self.kappa) else self.kappa
        return d


def candidates(preset: str, windows: Sequence[int] = WINDOWS) -> List[Params]:
    """All parameter combinations of a preset. With n = 0, alpha has no effect and is fixed to 0."""
    if preset not in PRESETS:
        raise KeyError(f"unknown preset '{preset}', expected one of {sorted(PRESETS)}")
    grid = PRESETS[preset]
    out: List[Params] = []
    for w in windows:
        for kappa in grid['kappa']:
            for n in grid['n']:
                alphas = (0.0,) if n == 0.0 else grid['alpha']
                for alpha in alphas:
                    out.append(Params(window=int(w), n=float(n), alpha=float(alpha), kappa=float(kappa)))
    return out


def _as_counts(Y) -> np.ndarray:
    arr = np.asarray(Y, dtype=float)
    if arr.ndim != 2:
        raise ValueError('Y must be a 2-D array (weeks x targets)')
    return arr


def excitation_filter(Y, alpha: float) -> np.ndarray:
    """G[t] = alpha * G[t-1] + Y[t-1], G[0] = 0. Returns T+1 rows; row t uses weeks before t.

    Missing cells (nan) contribute 0.
    """
    Y = np.nan_to_num(_as_counts(Y), nan=0.0)
    T, V = Y.shape
    G = np.zeros((T + 1, V))
    for t in range(1, T + 1):
        G[t] = alpha * G[t - 1] + Y[t - 1]
    return G


def shrunk_rate(Y, window: int, kappa: float) -> np.ndarray:
    """m[t]: shrunk mean weekly count per target over the `window` weeks before t (T+1 rows, row 0 is nan).

    Missing cells (nan) are excluded from both the count S_v and the number of
    observed weeks w_v, so m_v = (S_v + kappa * m0) / (w_v + kappa) with
    m0 = sum(S) / sum(w). A target without observed weeks gets m0.
    """
    Y = _as_counts(Y)
    T, V = Y.shape
    observed = ~np.isnan(Y)
    C = np.vstack([np.zeros((1, V)), np.cumsum(np.where(observed, Y, 0.0), axis=0)])
    N = np.vstack([np.zeros((1, V)), np.cumsum(observed, axis=0)])
    t_idx = np.arange(T + 1)
    lo = np.maximum(t_idx - int(window), 0)
    S = C - C[lo]
    w = N - N[lo]
    with np.errstate(invalid='ignore', divide='ignore'):
        m0 = S.sum(axis=1, keepdims=True) / w.sum(axis=1, keepdims=True)
        if math.isinf(kappa):
            m = np.repeat(m0, V, axis=1)
        else:
            m = (S + kappa * m0) / (w + kappa)
            m = np.where(np.isnan(m), m0, m)
    m[0] = np.nan
    return m


def one_step_intensity(Y, params: Params) -> np.ndarray:
    """Forecast intensity for every week from the weeks before it.

    Returns T+1 rows: row t is the forecast for week t (row T is the week after
    the data). Rows with fewer than `window` weeks of history are nan.
    """
    Y = _as_counts(Y)
    lam = (1.0 - params.n) * shrunk_rate(Y, params.window, params.kappa)
    if params.n > 0.0:
        lam = lam + params.beta * excitation_filter(Y, params.alpha)
    lam[: params.window] = np.nan
    return lam


def _origin_state(Y: np.ndarray, params: Params, horizon: int):
    """(mu, H) for the week after the last week of Y."""
    T, V = Y.shape
    if T < params.window:
        raise ValueError(f'need at least {params.window} weeks of data, got {T}')
    if horizon < 1:
        raise ValueError('horizon must be >= 1')
    mu = (1.0 - params.n) * shrunk_rate(Y, params.window, params.kappa)[T]
    if params.n > 0.0:
        H = params.beta * excitation_filter(Y, params.alpha)[T]
    else:
        H = np.zeros(V)
    return mu, H


def forecast_intensity(Y, params: Params, horizon: int) -> np.ndarray:
    """Expected intensity for each of the `horizon` weeks after the last week of Y.

    Future counts are replaced by their expected value, so the excitation term
    decays towards the long-run mean m_v instead of to zero. 1 - exp(-value)
    of these intensities is an approximation of the weekly probability for
    weeks after the first (it ignores the spread of the future intensity).
    """
    Y = _as_counts(Y)
    mu, H = _origin_state(Y, params, horizon)
    out = np.empty((horizon, Y.shape[1]))
    for j in range(horizon):
        lam = mu + H
        out[j] = lam
        H = params.alpha * H + params.beta * lam
    return out


def horizon_probability(Y, params: Params, horizon: int) -> np.ndarray:
    """P(at least one incident in the `horizon` weeks after the last week of Y), exact under the model.

    While no incident occurs the excitation only decays (H, alpha*H, alpha^2*H, ...), so
    P(none) = exp(-(horizon * mu + H * (1 - alpha^horizon) / (1 - alpha))).
    """
    Y = _as_counts(Y)
    mu, H = _origin_state(Y, params, horizon)
    decay_sum = (1.0 - params.alpha ** horizon) / (1.0 - params.alpha)
    return prob_at_least_one(horizon * mu + H * decay_sum)


def prob_at_least_one(lam) -> np.ndarray:
    """P(count >= 1) for Poisson intensity lam."""
    return -np.expm1(-np.asarray(lam, dtype=float))
