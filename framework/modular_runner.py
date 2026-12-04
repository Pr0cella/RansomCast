from __future__ import annotations

"""
Run one model (built-in or plugin), optionally tune it, and forecast the weeks after the data.

Usage (from the repository root):
  python -m framework.modular_runner --list-models
  python -m framework.modular_runner --model hybrid --horizon 13 --opt-budget 20 --emit-reports

With --opt-budget > 0, random search scores parameter sets by one-week-ahead
log loss over the last --horizon weeks of the data, each forecast using only
earlier weeks. The forecast then starts the week after the last data week.
"""

import argparse
import os

import numpy as np
import pandas as pd

from .registry import register_model
from .adapters import BUILTIN_ADAPTERS
from .simple_opt_eval import RandomSearchOptimizer
from .reporter import SplitReporter
from .base import Artifacts
from .plugin_loader import discover_and_register_models
from .modular_backtest import build_context

from forecast import prepare_data
from evaluate import labels_from_counts, log_loss


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run a modular model with optional tuning and reporting.")
    parser.add_argument('--model', default='hybrid', help='Model id (built-in: baseline|contagion|hybrid|unified, or plugin id)')
    parser.add_argument('--horizon', type=int, default=1, help='Forecast horizon (weeks)')
    parser.add_argument('--train-window', type=int, default=26, help='Training window length (weeks)')
    parser.add_argument('--opt-budget', type=int, default=0, help='Random search trials. 0 disables tuning')
    parser.add_argument('--seed', type=int, default=0, help='Random search seed')
    parser.add_argument('--data', default=None, help='Optional incidents CSV path (else auto-resolve)')
    parser.add_argument('--emit-reports', action='store_true', help='Write predictions/calibration reports to output/')
    parser.add_argument('--plugins-dir', default=os.path.normpath(os.path.join(os.path.dirname(__file__), '..', 'plugins', 'models')), help='Directory to search for model plugins')
    parser.add_argument('--list-models', action='store_true', help='List available models (including plugins) and exit')
    args = parser.parse_args(argv)

    for cls in BUILTIN_ADAPTERS:
        register_model(cls)
    discover_and_register_models(args.plugins_dir)

    from . import registry as reg
    if args.list_models:
        print("Available models:")
        for mid in reg.list_models():
            print(" -", mid)
        return 0

    try:
        ModelCls = reg.get_model(args.model)
    except KeyError:
        print(f"[ERROR] Unknown model id '{args.model}'. Use --list-models to see options.")
        return 2
    model = ModelCls(horizon_weeks=args.horizon)

    Y_t, _, total_weeks, _ = prepare_data(args.data, args.train_window, args.horizon)
    if Y_t is None or total_weeks < args.train_window + args.horizon:
        print("[ERROR] Not enough data for the requested windows.")
        return 1

    if args.opt_budget > 0 and model.get_search_space():
        def objective(params):
            model.set_params(**params)
            nlls = []
            for t in range(total_weeks - args.horizon, total_weeks):
                state = model.fit(Y_t.iloc[t - args.train_window: t])
                p = model.predict_proba(state, build_context(Y_t, t, args.train_window))
                y = labels_from_counts(Y_t.iloc[t].values)
                if np.isfinite(y).any():
                    nlls.append(log_loss(y, p))
            return float(np.mean(nlls)) if nlls else float('inf')

        best, _ = RandomSearchOptimizer(seed=args.seed).optimize(model, None, objective, budget=args.opt_budget)
        if best:
            model.set_params(**best)
        print(f"Tuning done. Best params: {best}")

    # forecast the weeks after the last data week
    state = model.fit(Y_t.iloc[total_weeks - args.train_window:])
    preds = np.array([model.predict_proba(state, build_context(Y_t, total_weeks, args.train_window, step))
                      for step in range(args.horizon)])
    avg_weekly = preds.mean(axis=0)

    print(f"Model: {model.id} | Horizon: {args.horizon} | Train window: {args.train_window} weeks")
    print("Params:", model.get_params())
    print("Top targets (avg weekly prob):")
    for tgt, val in pd.Series(avg_weekly, index=Y_t.columns).sort_values(ascending=False).head(10).items():
        print(f" - {tgt}: {val:.2%}")

    if args.emit_reports:
        forecast_results = [{
            'model_config': f'{model.id} (modular)',
            'forecast_date': pd.Timestamp.now(),
            'forecast_start_week': Y_t.index[-1] + pd.Timedelta(weeks=1),
            'forecast_horizon_weeks': args.horizon,
            'forecast_probabilities': preds,
            'average_weekly_probabilities': avg_weekly,
            'horizon_probabilities': 1.0 - np.prod(1.0 - preds, axis=0),
            'target_labels': list(Y_t.columns),
            'params': model.get_params(),
        }]
        rep = SplitReporter()
        artifacts = Artifacts(run_id=pd.Timestamp.now().strftime('%Y%m%d-%H%M%S'), output_dir='output')
        rep.render_predictions(artifacts, forecast_results=forecast_results, export_md=True, export_json=True)
        # the calibration report summarizes artifacts written by the last `python forecast.py` run
        rep.render_calibration(artifacts, export_md=True, export_json=True)
        print("Reports written:")
        for p in (artifacts.predictions_md, artifacts.predictions_json, artifacts.calibration_md, artifacts.calibration_json):
            print(" -", p)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
