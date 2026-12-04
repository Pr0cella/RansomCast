from __future__ import annotations

import math
import random
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from .base import EvaluationMetrics, EvaluatorInterface, OptimizerInterface, SearchParam
from evaluate import brier, ece, log_loss


class RandomSearchOptimizer(OptimizerInterface):
    """Random search over a model's search space. Pass a seed for reproducible results."""

    def __init__(self, seed: Optional[int] = 0):
        self._rng = random.Random(seed)

    def _sample(self, p: SearchParam):
        rng = self._rng
        if p.kind == 'float':
            if p.step:
                n = int(math.floor((p.high - p.low) / p.step))
                return p.low + rng.randint(0, max(0, n)) * p.step
            return rng.uniform(p.low, p.high)
        if p.kind == 'int':
            return rng.randint(int(p.low), int(p.high))
        if p.kind == 'categorical':
            return rng.choice(list(p.values or []))
        raise ValueError(f"Unknown param kind: {p.kind}")

    def optimize(self, model, data, objective: Callable[[Dict[str, Any]], float],
                 budget: int = 50) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        space: List[SearchParam] = model.get_search_space()
        trials: List[Dict[str, Any]] = []
        best, best_score = None, float('inf')
        for _ in range(budget):
            params = {p.name: self._sample(p) for p in space}
            score = objective(params)
            trials.append({'params': params, 'score': score})
            if score < best_score:
                best_score, best = score, params
        return best or {}, trials


class SimpleEvaluator(EvaluatorInterface):
    """Log loss, Brier score and 10-bin ECE (see evaluate.py)."""

    def evaluate(self, preds: np.ndarray, labels: np.ndarray) -> EvaluationMetrics:
        return EvaluationMetrics(ece=ece(labels, preds), brier=brier(labels, preds), nll=log_loss(labels, preds))
