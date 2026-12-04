"""Synthetic weekly incident data for tests."""

import numpy as np
import pandas as pd


def target_labels(V):
    return [f"BL{i // 6} | sector-{i % 6}" for i in range(V)]


def iid_counts(T=260, V=60, seed=0, mean_rate=0.06):
    """Independent Poisson counts with constant, heterogeneous rates (no clustering)."""
    rng = np.random.default_rng(seed)
    rates = rng.gamma(0.7, mean_rate / 0.7, size=V)
    Y = rng.poisson(rates, size=(T, V)).astype(float)
    return _frame(Y)


def hawkes_counts(T=260, V=60, n=0.5, alpha=0.8, seed=0, mean_rate=0.06):
    """Counts from the model itself: lambda = (1-n) m_v + H, H(t) = alpha H(t-1) + n(1-alpha) Y(t-1)."""
    rng = np.random.default_rng(seed)
    m = rng.gamma(0.7, mean_rate / 0.7, size=V)
    beta = n * (1 - alpha)
    H = np.zeros(V)
    Y = np.zeros((T, V))
    for t in range(T):
        lam = (1 - n) * m + H
        Y[t] = rng.poisson(lam)
        H = alpha * H + beta * Y[t]
    return _frame(Y)


def _frame(Y):
    idx = pd.date_range('2020-01-06', periods=Y.shape[0], freq='7D', name='week')
    return pd.DataFrame(Y, index=idx, columns=target_labels(Y.shape[1]))


def to_incidents_csv(Y: pd.DataFrame, path: str, seed=0):
    """Write one CSV row per incident with the columns forecast.py expects."""
    rng = np.random.default_rng(seed)
    rows = []
    for week, row in Y.iterrows():
        for label, count in row.items():
            bl, sector = label.split(' | ')
            for _ in range(int(count)):
                day = week + pd.Timedelta(days=int(rng.integers(0, 7)))
                rows.append({'Company/Domain Name': 'synthetic', 'Group Name': 'synthetic',
                             'Discovered Date': day.strftime('%Y-%m-%d'), 'Sector': sector, 'Bundesland': bl})
    pd.DataFrame(rows).to_csv(path, index=False)
    return path
