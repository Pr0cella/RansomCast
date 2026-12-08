from __future__ import annotations

import itertools
import math
import random
import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

# values drawn for a float search parameter without `step`
CONTINUOUS_SAMPLES = 10


@dataclass
class SearchParam:
    name: str
    kind: str  # 'float' | 'int' | 'categorical'
    low: Optional[float] = None
    high: Optional[float] = None
    step: Optional[float] = None
    values: Optional[Sequence[Any]] = None


@dataclass
class EvaluationMetrics:
    ece: Optional[float] = None
    brier: Optional[float] = None
    nll: Optional[float] = None
    skill_vs_reference: Optional[float] = None


@dataclass
class Artifacts:
    run_id: str
    output_dir: str
    predictions_json: Optional[str] = None
    predictions_md: Optional[str] = None
    calibration_json: Optional[str] = None
    calibration_md: Optional[str] = None
    calibration_assets_dir: Optional[str] = None


def _json_safe(value):
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and math.isinf(value):
        return 'inf' if value > 0 else '-inf'
    return value


def search_values(p: SearchParam, rng: random.Random) -> List[Any]:
    """All values of one search parameter; a float range without step is sampled with `rng`."""
    if p.kind == 'categorical':
        return list(p.values or [])
    if p.kind == 'int':
        return list(range(int(p.low), int(p.high) + 1))
    if p.kind == 'float':
        if p.step:
            n = int(math.floor((p.high - p.low) / p.step + 1e-9))
            return [round(p.low + i * p.step, 12) for i in range(n + 1)]
        warnings.warn(f"search parameter '{p.name}' has no step; using {CONTINUOUS_SAMPLES} sampled values")
        return sorted(rng.uniform(p.low, p.high) for _ in range(CONTINUOUS_SAMPLES))
    raise ValueError(f"unknown search parameter kind: {p.kind}")


class ModelInterface(ABC):
    """Interface for forecast models.

    For a forecast origin t (the first week to forecast), `fit(train_df)` gets
    the `train_window` weeks before t and `predict_proba(state, context)` is
    called once per week ahead. `context` holds:

      Y_train  DataFrame, the same weeks as train_df
      Y_hist   DataFrame, all weeks before t
      step     int, weeks ahead of t (0 = week t)
      labels   DataFrame of target labels (index = target columns), or None

    Neither argument contains week t or later weeks; models must not need them.
    `predict_proba` returns P(at least one incident) per target column.

    Model contract:
      - the class can be created as cls(horizon_weeks=1);
      - fit and predict_proba keep no data-dependent state on self: state goes
        into the return value of fit, intermediate results into the `cache`
        argument of one_step_proba.

    The evaluation engine uses candidates(), min_history(), one_step_proba()
    and horizon_proba(). Their defaults work with fit and predict_proba only;
    models can override them, for example with a vectorized one_step_proba.
    """

    id: str
    name: str
    version: str
    train_window: int = 26  # weeks passed to fit(); runners assign it from --train-window

    def __init__(self, horizon_weeks: int = 1):
        self._horizon_weeks = horizon_weeks
        self._params: Dict[str, Any] = {}

    @property
    def horizon_weeks(self) -> int:
        return self._horizon_weeks

    def set_params(self, **params):
        """Merge `params` into the current parameters."""
        self._params.update(params)

    def replace_params(self, params: Dict[str, Any]) -> None:
        """Set the parameters to exactly `params`."""
        self._params = dict(params)

    def get_params(self) -> Dict[str, Any]:
        return dict(self._params)

    def describe_params(self) -> Dict[str, Any]:
        """Json-safe current parameters for reports (inf as 'inf')."""
        return {k: _json_safe(v) for k, v in self.get_params().items()}

    def required_features(self) -> List[str]:
        """Deprecated and unused."""
        return ['week', 'Target_V']

    @abstractmethod
    def get_search_space(self) -> List[SearchParam]:
        ...

    @abstractmethod
    def fit(self, train_df) -> Any:
        """Return a model state to be used in predict_proba."""
        ...

    @abstractmethod
    def predict_proba(self, state: Any, context: Dict[str, Any]) -> np.ndarray:
        ...

    def candidates(self, max_candidates: Optional[int] = None, seed: int = 0) -> List[Dict[str, Any]]:
        """Parameter sets searched during selection.

        Default: the product of get_search_space() values, each laid over the
        current parameters. Above `max_candidates`, a subset drawn with `seed`
        is returned in product order, so repeated calls give the same set.
        """
        base = self.get_params()
        space = self.get_search_space()
        if not space:
            return [base]
        rng = random.Random(seed)
        names = [p.name for p in space]
        values = [search_values(p, rng) for p in space]
        total = math.prod(len(v) for v in values)
        if total == 0:
            raise ValueError(f"search space of model '{getattr(self, 'id', type(self).__name__)}' has no values")
        if max_candidates is None or total <= max_candidates:
            combos = itertools.product(*values)
        else:
            combos = (_combo_at(values, i) for i in sorted(rng.sample(range(total), int(max_candidates))))
        return [{**base, **dict(zip(names, combo))} for combo in combos]

    def min_history(self) -> int:
        """Weeks needed before the first forecast with the current parameters (>= 1)."""
        return int(self.train_window)

    def one_step_proba(self, Y, labels=None, cache: Optional[dict] = None) -> np.ndarray:
        """One-week-ahead P(>=1) for every week of Y with the current parameters.

        Returns shape (T+1, V): row t uses only weeks before t, row T is the
        week after the data, rows before min_history() are nan. The default
        calls fit and predict_proba once per week.
        """
        start = self.min_history()
        if start < 1:
            raise ValueError('min_history() must be >= 1')
        T, V = Y.shape
        out = np.full((T + 1, V), np.nan)
        for t in range(start, T + 1):
            train = Y.iloc[max(0, t - self.train_window):t]
            state = self.fit(train)
            ctx = {'Y_train': train, 'Y_hist': Y.iloc[:t], 'step': 0, 'labels': labels}
            out[t] = np.asarray(self.predict_proba(state, ctx), dtype=float)
        return out

    def horizon_proba(self, Y, horizon: int, labels=None) -> Optional[np.ndarray]:
        """Exact P(>=1 in `horizon` weeks after Y) under the model, or None without a closed form."""
        return None


def _combo_at(values: List[List[Any]], index: int) -> Tuple[Any, ...]:
    """Element `index` of itertools.product(*values), without building the product."""
    out = []
    for vals in reversed(values):
        index, r = divmod(index, len(vals))
        out.append(vals[r])
    return tuple(reversed(out))


class OptimizerInterface(ABC):
    @abstractmethod
    def optimize(self,
                 model: ModelInterface,
                 data,
                 objective: Callable[[Dict[str, Any]], float],
                 budget: int = 50) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        """Return best_params, trials list with {'params','score'}"""
        ...


class EvaluatorInterface(ABC):
    @abstractmethod
    def evaluate(self, preds: np.ndarray, labels: np.ndarray) -> EvaluationMetrics:
        ...


class ReporterInterface(ABC):
    @abstractmethod
    def render_predictions(self, artifacts: Artifacts, **kwargs) -> None:
        ...

    @abstractmethod
    def render_calibration(self, artifacts: Artifacts, **kwargs) -> None:
        ...
