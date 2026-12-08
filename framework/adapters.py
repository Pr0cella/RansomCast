"""Built-in model adapters: the presets of model.py behind ModelInterface."""

from __future__ import annotations

import dataclasses
import math
from typing import Any, List, Optional

import numpy as np

from .base import ModelInterface, SearchParam, _json_safe
from evaluate import PresetForecaster
from model import PRESETS, WINDOWS, Params, candidates, forecast_intensity, horizon_probability, prob_at_least_one


class _PresetAdapter(ModelInterface):
    """Forecasts from the full history before the origin (context['Y_hist']); no fitting step.

    The engine methods are vectorized and give the same values as the preset
    path in evaluate.py (same cache keys and operation order).
    """

    preset: str = 'unified'
    defaults: dict = {}

    def get_search_space(self) -> List[SearchParam]:
        grid = PRESETS[self.preset]
        space = [SearchParam('window', kind='categorical', values=list(WINDOWS))]
        for name in ('n', 'alpha', 'kappa'):
            if len(grid[name]) > 1:
                space.append(SearchParam(name, kind='categorical', values=list(grid[name])))
        return space

    def params(self) -> Params:
        merged = {**self.defaults, **self.get_params()}
        return Params(window=int(merged['window']), n=float(merged['n']), alpha=float(merged['alpha']),
                      kappa=float(merged['kappa']))

    def fit(self, train_df) -> Any:
        return {}

    def predict_proba(self, state: Any, context: dict) -> np.ndarray:
        hist = context.get('Y_hist')
        if hist is None:
            hist = context['Y_train']
        step = int(context.get('step', 0))
        lam = forecast_intensity(np.asarray(hist, dtype=float), self.params(), step + 1)[step]
        return prob_at_least_one(lam)

    # --- engine methods ------------------------------------------------------

    def candidates(self, max_candidates: Optional[int] = None, seed: int = 0) -> List[dict]:
        """The preset grid of model.candidates, in its order; never subset."""
        return [dataclasses.asdict(p) for p in candidates(self.preset)]

    def describe_params(self) -> dict:
        """Params.as_dict() (as in the preset path), then any extra parameters of subclasses."""
        out = self.params().as_dict()
        out.update({k: _json_safe(v) for k, v in self.get_params().items() if k not in out})
        return out

    def min_history(self) -> int:
        return int(self.params().window)

    def one_step_intensity(self, Y, cache: Optional[dict] = None) -> np.ndarray:
        """(T+1, V) one-week-ahead intensity; plugins that extend a preset build on this."""
        return PresetForecaster().intensity(Y, self.params(), {} if cache is None else cache)

    def one_step_proba(self, Y, labels=None, cache: Optional[dict] = None) -> np.ndarray:
        return prob_at_least_one(self.one_step_intensity(Y, cache))

    def horizon_proba(self, Y, horizon: int, labels=None) -> np.ndarray:
        return horizon_probability(np.asarray(Y, dtype=float), self.params(), horizon)


class PooledAdapter(_PresetAdapter):
    id = 'pooled'
    name = 'Pooled rate (reference)'
    version = '0.1.0'
    preset = 'pooled'
    defaults = {'window': 26, 'n': 0.0, 'alpha': 0.0, 'kappa': math.inf}


class BaselineAdapter(_PresetAdapter):
    id = 'baseline'
    name = 'Baseline (shrunk historical rate)'
    version = '0.1.0'
    preset = 'baseline'
    defaults = {'window': 26, 'n': 0.0, 'alpha': 0.0, 'kappa': 1.0}


class ContagionAdapter(_PresetAdapter):
    id = 'contagion'
    name = 'Contagion (pooled rate + excitation)'
    version = '0.1.0'
    preset = 'contagion'
    defaults = {'window': 26, 'n': 0.3, 'alpha': 0.8, 'kappa': math.inf}


class HybridAdapter(_PresetAdapter):
    id = 'hybrid'
    name = 'Hybrid (per-target rate + excitation)'
    version = '0.1.0'
    preset = 'hybrid'
    defaults = {'window': 26, 'n': 0.3, 'alpha': 0.8, 'kappa': 0.0}


class UnifiedAdapter(_PresetAdapter):
    id = 'unified'
    name = 'Unified (all parameters searched)'
    version = '0.1.0'
    preset = 'unified'
    defaults = {'window': 26, 'n': 0.3, 'alpha': 0.8, 'kappa': 4.0}


BUILTIN_ADAPTERS = (PooledAdapter, BaselineAdapter, ContagionAdapter, HybridAdapter, UnifiedAdapter)
PRESET_IDS = frozenset(cls.id for cls in BUILTIN_ADAPTERS)
