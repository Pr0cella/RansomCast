# RansomCast

![Version](https://img.shields.io/badge/version-0.1.0-blue) ![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white) [![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-green)](LICENSE) ![Dependencies](https://img.shields.io/badge/dependencies-numpy%20%7C%20pandas-lightgrey)

Weekly probabilities of a reported ransomware incident for each German federal
state and economic sector, with a check of how well the method forecast the
recent past.

## Purpose and function

RansomCast reads weekly incident counts per Bundesland and sector (a
*target*). It estimates the probability of at least one reported incident per
target and week, and scores the same method on weeks it has not seen. The
method works for weekly event counts of any labeled groups; see
[Other datasets](#other-datasets).

| Output | What you get |
| --- | --- |
| `output/predictions.md`, `.json` | Probability per target for the coming weeks, risk band, selected parameters |
| `output/calibration.md`, `.json` | Backtest scores against a simple reference, reliability tables |
| `output/calibration_assets/` | Reliability plots, per-bin and per-segment tables |

Features include:

- Forecasts use only data from before the forecast week.
- Rates of targets with few incidents are pulled towards the overall rate.
- Recent incidents can raise a target's short-term rate.
- Missing weeks are left out of rate estimates and scores.
- Parameters are selected and tested on held-out weeks.
- A synthetic demo dataset with known ground truth is included.

**Status:** proof of concept, tested on synthetic data only. No real incident
data is included.

## Usage

Requires **Python 3.10 or newer** with numpy and pandas; matplotlib is
optional (plots). Run all commands from the project root.

```sh
python -m pip install -r requirements.txt

# forecast, backtest of all presets, reports in output/
python forecast.py --data demo-data/scenarios/canonical/weekly_panel.csv

# backtest only; save results as CSV or Markdown
python evaluate.py --data <panel.csv> --models pooled,unified --export-csv
```

`evaluate.py` takes `--data`, `--test-weeks`, `--select-weeks` and
`--refit-every` (see [Options](#options)), plus `--models`, `--out-dir`,
`--export-csv` and `--export-md`. `example.py` shows the same steps from
Python.

### Input

| Format | Required columns | Notes |
| --- | --- | --- |
| Weekly panel (recommended) | `Bundesland`, `Sector`, `week_start`, `observed_count` | One row per target and week. Empty count or `observation_status = missing` marks a missing week. |
| Incident list | `Bundesland`, `Sector`, `Discovered Date` | One row per incident. Only targets with incidents appear; missing weeks cannot be marked. |

Weeks start on Monday. Sector names should come from the STIX 2.1 industry
sector vocabulary; other values are accepted. Put your own data in `data/`,
which git ignores.

### Options

| Flag | Purpose |
| --- | --- |
| `--data PATH` | Input CSV. Default: `INCIDENTS_CSV`, then `data/weekly_panel.csv`, then `data/incidents.csv`. |
| `--model NAME` | Preset used for the forecast (see [Method](#method)). Default: `unified`. |
| `--horizon N` | Forecast weeks. Default: 13. |
| `--select-weeks N` | Weeks used to select parameters. Default: 52. |
| `--test-weeks N` | Weeks scored in the backtest. Default: 52. |
| `--refit-every N` | Weeks between parameter re-selection in the backtest. Default: 4. |
| `--output-dir PATH` | Report directory. Default: `output/`. |
| `--no-diagnostics` | Skip the backtest. |

`EXPORT_MD=false` or `EXPORT_JSON=false` skips a report format.
`CALIBRATION_N_BINS` and `CAL_MIN_COUNT_PER_BIN` set the reliability bins.

### Other datasets

The model is tuned for sparse weekly incident counts, but nothing in it is
specific to ransomware or Germany. It applies to weekly event counts for any
set of labeled groups, where the question is whether at least one event occurs
per group and week.

- **CSV input:** put the two group labels in the `Bundesland` and `Sector`
  columns, for example region and product. For one label, set `Sector` to a
  constant. Targets are named `<Bundesland> | <Sector>`; the second label is
  lowercased.
- **Python:** `backtest_presets`, `select_params` and `forecast_intensity`
  take a table of weeks x groups with a weekly date index (empty = missing
  week); see `example.py`.

Requirements and limits:

- Counts must be non-negative whole numbers in consecutive weekly steps. Other
  values (amounts, measurements) do not fit the model. Counts are not checked:
  in a weekly panel, values that are not numbers become missing weeks, and
  negative or fractional values are used as given.
- The backtest needs at least test + selection + 8 weeks (112 by default).
- The parameter grid, the risk bands (`PROBABILITY_BANDS` in `forecast.py`)
  and the report text are set for this use case. Check them for other data.
- Results on other data are not validated. Run the backtest and compare with
  `pooled` before you use the forecasts.

[docs/other-datasets.md](docs/other-datasets.md) gives example datasets,
related models in other fields and plugin examples for extensions.

### Custom models

A custom model is a subclass of `framework.base.ModelInterface` in a file in
`plugins/models/`. Files there are found automatically; see
`plugins/models/example_custom.py`.

| Member | Purpose |
| --- | --- |
| `id`, `name`, `version` | `id` is the name used with `--model` |
| `fit(train_df)` | Gets the last `--train-window` weeks (weeks x targets, missing weeks empty); returns any state |
| `predict_proba(state, context)` | Returns P(at least one event) per target. `context` holds `Y_train`, `Y_hist` (all weeks before the forecast week) and `step` (weeks ahead, 0 = first) |
| `get_search_space()` | Parameters for random search (`SearchParam`); empty list disables tuning |
| `required_features()` | Must be defined, but the framework does not use it; return `['week', 'Target_V']` |

Models never receive the forecast week or later weeks.

```sh
python -m framework.scaffold_plugin --id <id>       # new plugin from template
python -m framework.modular_runner --list-models    # presets and plugins
python -m framework.modular_runner --model <id> --horizon 13 --opt-budget 20
python -m framework.modular_backtest --model <id> --model unified --export-csv
python -m framework.compare_backtests --old output --new output  # last 2 runs
python -m framework.validate_cli                    # check forecast.py reports
```

| Flag | Purpose |
| --- | --- |
| `--data PATH` | Input CSV, found as for `forecast.py`. |
| `--model ID` | Model to run. Repeat in `modular_backtest` for several. `modular_runner` default: `hybrid`. |
| `--all-models` | `modular_backtest`: run all presets and plugins. |
| `--train-window N` | Weeks passed to `fit`. Default: 26. |
| `--test-window N` | Weeks scored by `modular_backtest`. Default: 13. |
| `--horizon N` | Weeks forecast by `modular_runner`. Default: 1. |
| `--opt-budget N` | Random search trials. Default: 0 (off). `modular_runner` scores them on the last `--horizon` weeks of data, `modular_backtest` on up to 3 weeks before the test weeks. |
| `--seed N` | Random search seed. Default: 0. |
| `--plugins-dir PATH` | Plugin directory. Default: `plugins/models/`. |
| `--export-csv`, `--export-md` | `modular_backtest`, `compare_backtests`: save results. `compare_backtests` reads the CSV files. |
| `--out-dir PATH` | Directory for exports. Default: `output/`. |
| `--emit-reports` | `modular_runner`: write `predictions.md` and `.json` for the model to `output/`, replacing those of `forecast.py`. `calibration.md` and `.json` are rebuilt from the last `forecast.py` run and do not describe the plugin. |

Plugins get a simpler evaluation than the presets: one-week-ahead scores
against `pooled` with fixed parameters, no interval for the skill and no
reliability tables. For the presets, `evaluate.py` is the reference method.
[docs/other-datasets.md](docs/other-datasets.md#extending-the-model-with-plugins)
lists the differences.

## Method

For target $v$ in week $t$, the weekly count is modeled as Poisson with mean

$$\lambda_{v,t} = (1-n)\,m_{v,t} + H_{v,t}, \qquad H_{v,t} = \alpha H_{v,t-1} + n(1-\alpha)\,Y_{v,t-1}, \qquad m_{v,t} = \frac{S_{v,t} + \kappa\,\bar m_t}{w_{v,t} + \kappa}$$

The forecast probability is $p_{v,t} = 1 - e^{-\lambda_{v,t}}$.

- $S_{v,t}$, $w_{v,t}$: incidents and observed weeks of the target in the last
  $W$ weeks. $\bar m_t$: mean weekly count over all targets in the same weeks.
- $\kappa$: how strongly a target's rate is pulled towards $\bar m_t$, in weeks
  of data.
- $H_{v,t}$: decaying memory of the target's own recent incidents. $\alpha$ is
  the weekly decay and $n$ the share of incidents attributed to this memory.
  Missing weeks add nothing to it. With $n < 1$ the long-run mean of
  $\lambda_{v,t}$ equals $m_{v,t}$.

For a horizon of $h$ weeks, the probability of at least one incident is
computed exactly under the model. The average weekly probability, used for the
risk bands, uses expected intensities for weeks after the first.

| Preset | Restriction |
| --- | --- |
| `pooled` | $n = 0$, $\kappa = \infty$: one rate for all targets (reference) |
| `baseline` | $n = 0$, $\kappa = 1$ |
| `contagion` | $\kappa = \infty$ |
| `hybrid` | $\kappa = 0$ |
| `unified` | none (default) |

Free parameters are taken from the grid $W \in \{8, 26, 52\}$,
$n \in \{0, 0.1, \dots, 0.8\}$, $\alpha \in \{0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95\}$
and $\kappa \in \{0, 1, 4, 13, 52, \infty\}$.

## Evaluation

Week counts below are the defaults (see [Options](#options)).

- **Selection:** the grid point with the lowest log loss over the last 52
  weeks, each week forecast from earlier weeks only.
- **Backtest:** the last 52 weeks. Every 4 weeks the parameters are re-selected
  using earlier weeks only.
- **Scores:** log loss, Brier score, expected calibration error (10 bins), and
  mean forecast compared with the observed rate. Missing weeks are excluded.
- **Skill:** percent reduction in log loss against `pooled`. The 95% interval
  comes from resampling 4-week blocks of test weeks. It does not include the
  uncertainty of parameter selection.

The backtest needs at least test + selection + 8 weeks of data.

### Demo results

`unified` on each scenario of the demo dataset (one realization each, last 52
weeks):

| Scenario | How the data was generated | Skill vs `pooled` [95% CI] | Mean forecast / observed |
| --- | --- | --- | --- |
| canonical | Correlated rates, national quarterly totals fixed | +4.00% [+2.59, +5.33] | 0.0250 / 0.0280 |
| poisson_independent | Same constant rate everywhere | +0.06% [−0.09, +0.18] | 0.0210 / 0.0204 |
| heterogeneous_clustered | This model, $n = 0.4$, $\alpha = 0.65$ | +11.27% [+7.76, +14.54] | 0.0186 / 0.0185 |
| overdispersed | Extra-Poisson variation, no clustering | +0.11% [−0.32, +0.76] | 0.0213 / 0.0173 |
| structural_drift | Rate shift at week 78, no clustering | +6.05% [+4.56, +8.19] | 0.0282 / 0.0274 |
| incomplete_observations | Clustered, 531 missing and 139 partial weeks | +9.91% [+6.10, +13.33] | 0.0171 / 0.0172 |

Reproduce with
`python evaluate.py --data demo-data/scenarios/<scenario>/weekly_panel.csv`.

## Demo dataset

Synthetic weekly counts for 224 targets (16 states x 14 sectors) over 156
weeks, 2023-07-03 to 2026-06-28. No event or victim in it is real.

In `canonical`, the national quarterly totals equal the BSI counts of presumed
leak-listed German organizations, 2023 Q3 to 2026 Q2 (742 in total). Regional
and sector shares are invented from population and business-register proxies
plus random variation, so results say nothing about real regional or sector
risk. The other scenarios test the model under known conditions.

| Scenario | How the counts are generated | Events |
| --- | --- | --- |
| `canonical` | Fixed national quarterly totals; correlated weekly and per-target rate changes | 742 |
| `poisson_independent` | One constant rate for all targets | 721 |
| `heterogeneous_clustered` | Different rates per target; self-exciting as in [Method](#method), $n = 0.4$, $\alpha = 0.65$ | 694 |
| `overdispersed` | Different rates; negative binomial counts (shape 0.08) | 717 |
| `structural_drift` | Different rates; from week 78 the total rate rises by 45% and target rates are reshuffled | 910 |
| `incomplete_observations` | As `heterogeneous_clustered`, with reporting gaps and delays (584 of 738 events visible) | 738 |

```
demo-data/
├── scenarios/<scenario>/
│   ├── weekly_panel.csv     # model input: every target and week
│   └── incidents.csv        # same counts, one row per incident
├── ground_truth/            # true counts and rates per scenario (for evaluation only)
├── reference/               # BSI totals, population, sector proxies, SOURCES.md
├── generate_dataset.py      # deterministic generator (standard library only)
├── validate_dataset.py      # structure, totals and hash checks
└── manifest.json            # seeds, parameters, SHA-256 hashes
```

Panel columns: `group_id` (`<region_id>|<Sector>`), `region_id`, `Bundesland`,
`Sector`, `week_start` (Monday), `split`, `observed_count` (empty when
missing) and `observation_status` (`observed`, `missing` or `partial`, where
some events arrived late). `split` marks weeks 0–77 as train, 78–103 as
validation and 104–155 as test; the default backtest scores the test weeks.

Ground truth adds `true_count`, `expected_count`, `base_rate`, `history_state`
and `latent_multiplier`. `expected_count` is the true mean of the generating
process. In `canonical` it depends on the whole quarter's total, so it is not
a forecast that could have been made at the time. Keep ground truth out of
model inputs.

Limitations: one realization per scenario. The BSI series counts leak-listed
organizations: one attack can list several, and unlisted attacks are missing.
Only 14 sectors are covered (no public administration). The `partial` flag is
known only because the data is synthetic.

**Do not edit the dataset files.** `manifest.json` records their hashes, and
the same seed always produces identical files. To create a new realization,
always pass `--output`; without it, the generator overwrites the bundled data:

```sh
python demo-data/generate_dataset.py --seed 7 --output /tmp/replicate
```

## Project structure

```
├── forecast.py          # data input, forecast run, reports
├── model.py             # rate estimate, memory term, forecasts
├── evaluate.py          # parameter selection, backtest, scores, diagnostics
├── example.py           # minimal Python usage
├── framework/           # plugin interface and command-line tools
├── plugins/models/      # example plugins
├── docs/                # use with other datasets, plugin examples
├── tests/               # unit and regression tests
├── demo-data/           # synthetic dataset (byte-exact, see .gitattributes)
└── data/                # your own data (ignored by git)
```

## Checks

```sh
python -m unittest discover -s tests -t .
python demo-data/validate_dataset.py
```

## Limitations

- A selected $n > 0$ does not show contagion. Shared shocks and rate shifts
  also produce it (`structural_drift`).
- Rising rates are under-forecast, because the rate estimate lags (`canonical`).
- With extra-Poisson variation, probabilities are too high (`overdispersed`).
- Parameters are shared across targets; forecasts have no intervals.
- Leak-site and public reports give publication dates, not attack dates, and
  their coverage changes over time.

## License

Apache License 2.0. See [LICENSE](LICENSE). Sources of the demo dataset's
reference values are listed in
[demo-data/reference/SOURCES.md](demo-data/reference/SOURCES.md).
