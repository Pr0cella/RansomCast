# Changelog

All notable changes to this project will be documented in this file.

## [0.1.0] - 2026-12-04

Initial release. Rebuilt from an earlier, archived prototype.

### Model
- Self-exciting Poisson model for weekly counts per Bundesland x sector, with partial pooling of target rates. Parameters: `window`, `n` (branching ratio), `alpha` (decay) and `kappa` (shrinkage). The long-run mean of the forecast equals the estimated rate.
- Presets: `pooled`, `baseline`, `contagion`, `hybrid` and `unified` (default). All are restrictions of the same model.
- Forecasts use only weeks before the forecast week. Multi-week forecasts propagate expected intensities. The probability of at least one incident within the horizon is exact under the model.

### Input
- Weekly panel CSV (`Bundesland`, `Sector`, `week_start`, `observed_count`, optional `observation_status`). It gives the complete target list. Missing cells are excluded from rate estimates and from all scores.
- Incident list CSV (`Bundesland`, `Sector`, `Discovered Date`), aggregated to Monday-start weeks.

### Evaluation
- Parameter selection by grid search on one-week-ahead log loss.
- Nested rolling-origin backtest that re-selects parameters from earlier weeks only.
- Metrics: log loss, Brier score, ECE, and calibration in the large (mean forecast vs observed rate).
- Skill against the `pooled` preset, with a 95% paired block-bootstrap interval.
- Reliability tables and plots with Wilson intervals, and ECE per Bundesland and sector.

### Outputs and tools
- `forecast.py` writes `predictions.(md|json)`, `calibration.(md|json)` and `calibration_assets/`.
- `evaluate.py` backtests the presets and exports CSV or Markdown.
- Plugin framework: `ModelInterface`, plugin discovery, seeded random search, `modular_runner`, `modular_backtest`, `compare_backtests`, `scaffold_plugin` and `validate_cli`.

### Data and tests
- Synthetic development dataset in `demo-data/`: six scenarios (224 targets, 156 weeks), ground truth, reference sources, generator and validator.
- Unit tests, including look-ahead checks and regression checks on the demo dataset.
