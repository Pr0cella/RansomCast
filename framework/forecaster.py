"""
Bridge from ModelInterface to the evaluation engine in evaluate.py, and the
leakage and output guard for plugins.

`ModelForecaster(model, labels)` implements the forecaster protocol described
in evaluate.py. A candidate is a parameter dict; every call first sets the
model's parameters to exactly that dict (replace_params), so no values carry
over between candidates.

`check_model(model_cls, Y, ...)` runs before a plugin is backtested. It checks,
for the default parameters and the first and last candidate, that
one_step_proba has the right shape, gives finite probabilities in [0, 1],
does not use the week it forecasts or later weeks, and keeps no hidden state
between calls.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .base import ModelInterface

# synthetic weekly index for array input (1970-01-05 is a Monday)
_EPOCH_MONDAY = '1970-01-05'
_FRAME_KEY = ('model_forecaster', 'frame')


def as_weekly_frame(Y) -> pd.DataFrame:
    """Y as a weeks x targets DataFrame; arrays get a synthetic weekly index and integer columns."""
    if isinstance(Y, pd.DataFrame):
        return Y
    arr = np.asarray(Y, dtype=float)
    return pd.DataFrame(arr, index=pd.date_range(_EPOCH_MONDAY, periods=arr.shape[0], freq='7D'))


def _check_labels(labels: Optional[pd.DataFrame], frame: pd.DataFrame) -> None:
    if labels is not None and not labels.index.equals(frame.columns):
        raise ValueError('labels index must equal the target columns of Y (same ids, same order)')


class ModelForecaster:
    """Forecaster protocol (see evaluate.py) for any ModelInterface instance."""

    def __init__(self, model: ModelInterface, labels: Optional[pd.DataFrame] = None):
        self.model = model
        self.labels = labels

    def _frame(self, Y, cache: Optional[dict] = None) -> pd.DataFrame:
        if cache is not None and _FRAME_KEY in cache:
            return cache[_FRAME_KEY]
        frame = as_weekly_frame(Y)
        _check_labels(self.labels, frame)
        if cache is not None:
            cache[_FRAME_KEY] = frame
        return frame

    def proba(self, Y, cand: Dict[str, Any], cache: dict) -> np.ndarray:
        frame = self._frame(Y, cache)
        self.model.replace_params(cand)
        return np.asarray(self.model.one_step_proba(frame, self.labels, cache), dtype=float)

    def min_history(self, cand: Dict[str, Any]) -> int:
        self.model.replace_params(cand)
        return int(self.model.min_history())

    def describe(self, cand: Dict[str, Any]) -> dict:
        self.model.replace_params(cand)
        return self.model.describe_params()

    def forecast(self, Y, cand: Dict[str, Any], horizon: int):
        """Weekly P(>=1) for the `horizon` weeks after Y, and the exact horizon probability or None.

        fit is called once on the last train_window weeks; predict_proba gets
        the same history for every step.
        """
        if horizon < 1:
            raise ValueError('horizon must be >= 1')
        frame = self._frame(Y)
        self.model.replace_params(cand)
        T = len(frame)
        train = frame.iloc[max(0, T - self.model.train_window):]
        state = self.model.fit(train)
        weekly = np.array([np.asarray(self.model.predict_proba(
            state, {'Y_train': train, 'Y_hist': frame, 'step': step, 'labels': self.labels}), dtype=float)
            for step in range(horizon)])
        horizon_p = self.model.horizon_proba(frame, horizon, self.labels)
        return weekly, (None if horizon_p is None else np.asarray(horizon_p, dtype=float))


class ModelCheckError(ValueError):
    """A model failed the leakage and output guard."""


def _fail(check: str, model_id: str, cand: dict, detail: str):
    raise ModelCheckError(f"model '{model_id}' failed check '{check}' for parameters {cand}: {detail}")


def _first_difference(a: np.ndarray, b: np.ndarray):
    diff = ~((a == b) | (np.isnan(a) & np.isnan(b)))
    return tuple(int(i) for i in np.argwhere(diff)[0]) if diff.any() else None


def _unique(cands: Sequence[dict]) -> List[dict]:
    seen, out = set(), []
    for c in cands:
        key = repr(sorted(c.items(), key=lambda kv: kv[0]))
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


def check_model(model_cls, Y, labels: Optional[pd.DataFrame] = None, train_window: int = 26,
                cands: Optional[Sequence[dict]] = None, n_origins: int = 3, seed: int = 0) -> List[dict]:
    """Leakage and output guard; raises ModelCheckError on the first failure.

    Checks the default parameters and the first and last of `cands` (default:
    the model's candidates()). Every check uses fresh instances and a new
    cache per data set. Returns the parameter sets that were checked.

      shape        one_step_proba returns (T+1, V)
      range        rows >= min_history are finite and in [0, 1]; nan only where
                   every target is missing for the whole history window
      lookahead    changing weeks >= t0 does not change rows <= t0
      state        an instance that has seen other data gives the same results
                   as fresh instances
    """
    frame = as_weekly_frame(Y)
    _check_labels(labels, frame)
    T, V = frame.shape
    values = frame.to_numpy(dtype=float)
    rng = np.random.default_rng(seed)

    def fresh(cand):
        m = model_cls(horizon_weeks=1)
        m.train_window = int(train_window)
        m.replace_params(cand)
        return m

    template = model_cls(horizon_weeks=1)
    template.train_window = int(train_window)
    if cands is None:
        cands = template.candidates()
    checked = _unique([template.get_params()] + ([cands[0], cands[-1]] if len(cands) else []))
    model_id = getattr(model_cls, 'id', model_cls.__name__)

    for cand in checked:
        m = fresh(cand)
        start = int(m.min_history())
        if start < 1:
            _fail('range', model_id, cand, 'min_history() must be >= 1')
        if start >= T:
            _fail('range', model_id, cand, f'min_history() = {start} leaves no week to check in {T} weeks')
        p = np.asarray(m.one_step_proba(frame, labels, {}), dtype=float)

        # shape
        if p.shape != (T + 1, V):
            _fail('shape', model_id, cand, f'expected {(T + 1, V)}, got {p.shape}')

        # range
        rows = p[start:]
        observed_before = np.array([np.isfinite(values[max(0, t - start):t]).any() for t in range(start, T + 1)])
        bad_nan = ~np.isfinite(rows) & observed_before[:, None]
        if bad_nan.any():
            r, c = np.argwhere(bad_nan)[0]
            _fail('range', model_id, cand, f'non-finite probability at row {start + r}, column {frame.columns[c]!r}')
        out_of_range = np.isfinite(rows) & ((rows < 0.0) | (rows > 1.0))
        if out_of_range.any():
            r, c = np.argwhere(out_of_range)[0]
            _fail('range', model_id, cand, f'probability {rows[r, c]} outside [0, 1] at row {start + r}, '
                                           f'column {frame.columns[c]!r}')

        # lookahead
        origins = sorted({int(t) for t in np.linspace(start + 1, T - 1, n_origins)} - {T}) if T - 1 > start else []
        perturbed = None
        for t0 in origins:
            Z = frame.copy()
            Z.iloc[t0:] = rng.poisson(3.0, size=(T - t0, V)).astype(float)
            q = np.asarray(fresh(cand).one_step_proba(Z, labels, {}), dtype=float)
            where = _first_difference(p[: t0 + 1], q[: t0 + 1])
            if where is not None:
                _fail('lookahead', model_id, cand, f'row {where[0]}, column {frame.columns[where[1]]!r} changed '
                                                   f'when weeks >= {t0} were changed')
            perturbed = (Z, q)

        # state
        if perturbed is not None:
            Z, q = perturbed
            q_same = np.asarray(m.one_step_proba(Z, labels, {}), dtype=float)
            p_again = np.asarray(m.one_step_proba(frame, labels, {}), dtype=float)
            for name, a, b in (('other data', q_same, q), ('repeated call', p_again, p)):
                where = _first_difference(a, b)
                if where is not None:
                    _fail('state', model_id, cand, f'{name}: row {where[0]}, column {frame.columns[where[1]]!r} '
                                                   'differs from a fresh instance')
    return checked
