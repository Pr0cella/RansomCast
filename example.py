"""Minimal use of the model and evaluator from Python (run from the repository root)."""

import pandas as pd

from forecast import prepare_data
from model import forecast_intensity, prob_at_least_one
from evaluate import backtest_presets, format_table, select_params, summary_rows

Y_t, n_targets, total_weeks, _ = prepare_data('demo-data/scenarios/canonical/weekly_panel.csv')

# backtest all presets over the last 52 weeks (needs about 3 years of weekly data)
results = backtest_presets(Y_t, test_weeks=52, select_weeks=52)
print(format_table(summary_rows(results)))

# select parameters on the last 52 weeks and forecast 13 weeks ahead
params = select_params(Y_t, 'unified', select_weeks=52)
weekly = prob_at_least_one(forecast_intensity(Y_t.to_numpy(dtype=float), params, horizon=13))
print(params)
print(pd.Series(weekly.mean(axis=0), index=Y_t.columns).sort_values(ascending=False).head(10))
