"""Built-in model adapters: the presets of model.py behind ModelInterface."""

from __future__ import annotations

import math
from typing import Any, List

import numpy as np

from .base import ModelInterface, SearchParam
from model import PRESETS, WINDOWS, Params, forecast_intensity, prob_at_least_one


class _PresetAdapter(ModelInterface):
    """Forecasts from the full history before the origin (context['Y_hist']); no fitting step."""

    preset: str = 'unified'
    defaults: dict = {}

    def required_features(self) -> List[str]:
        return ['week', 'Target_V']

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
