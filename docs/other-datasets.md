# Using RansomCast with other datasets

RansomCast is tuned for weekly ransomware incident counts per German federal
state and sector. The model itself only sees a table of weekly counts per
group, so it can be used for other event data with the same structure. This
page describes when the model fits, related models in other fields, example
datasets, and how custom models extend it through the framework.

Results on data other than the synthetic demo dataset are not validated.

## When the model fits

| Model part | Assumption | Check in your data |
| --- | --- | --- |
| Weekly counts per group | Non-negative whole numbers in consecutive weeks; many zero weeks are fine | Events can be dated and assigned to one group |
| Group rate ($W$, $\kappa$) | Groups differ in rate; groups with few events borrow from the overall rate | Events are rare per group |
| Memory term ($n$, $\alpha$) | An event raises the rate of the same group for some weeks, then decays | Repeat or follow-on events are plausible |
| Poisson counts | Given the rate, the variance is about equal to the mean | Few weeks with unusually many events |

The model has no seasonality, no trend beyond the moving window, no spill-over
between groups and no external variables (covariates). All parameters are
shared across groups. Custom models can add these (see
[Extending the model](#extending-the-model-with-plugins)).

## Related models in other fields

The same ideas, a background rate per group plus a short-term increase after
events, are used in several fields:

- **Infectious disease surveillance.** The endemic-epidemic model of Held,
  Höhle and Hofmann (2005), available as `hhh4` in the R package
  `surveillance` (Meyer, Held and Höhle 2017), models the mean count of unit
  $i$ in week $t$ as
  $\mu_{it} = \lambda\, y_{i,t-1} + \phi \sum_{j \ne i} w_{ji}\, y_{j,t-1} + e_{it}\,\nu_{it}$,
  with Poisson or negative binomial counts ($\lambda$ is a weight here, not
  the intensity). RansomCast with $\alpha = 0$ has the same form without the
  neighbour term: $(1-n)\,m_{v,t} + n\,Y_{v,t-1}$. The group rate $m_{v,t}$
  is the estimate under a gamma prior centred on the overall rate with a
  weight of $\kappa$ weeks, the idea behind empirical Bayes rates in disease
  mapping (Clayton and Kaldor 1987).
- **Crime.** Mohler et al. (2011) model residential burglary in Los Angeles
  with self-exciting point processes taken from earthquake aftershock models.
  Near-repeat studies (Johnson and Bowers 2004) find that burglary risk rises
  briefly near a recent burglary.
- **Terrorism.** Porter and White (2012) model daily attacks in Indonesia,
  1994 to 2007. The probability of a day with at least one attack follows a
  self-exciting process, the same quantity that RansomCast forecasts per week.
- **Cyber incidents.** Baldwin et al. (2017) find contagion between attacks on
  different network ports. Bessy-Roland, Boumezoued and Hillairet (2021) fit
  multivariate self-exciting (Hawkes) processes to public data breach records
  by attack type and sector, and find them better than Poisson models.

These studies use related models on their own data. They show that the model
structure is common in these fields; they do not show that RansomCast forecasts
those datasets well.

## Example datasets

| Dataset | `Bundesland` column | `Sector` column | Check |
| --- | --- | --- | --- |
| Notifiable disease cases (weekly reports) | District | Age group | Strong seasonality; spread to neighbouring districts; late reports (`partial`) |
| Police-recorded burglaries | Police district | Premises type | Near-repeat effects act over short times and distances; weekly district totals can hide them |
| Data breach or leak-site reports in other countries | Country or state | Sector or breach type | Publication date instead of incident date; changes in source coverage |
| Attack or protest events from event datasets | Region | Event type | Daily data must be summed to weeks; several events on one day count once in P(at least one) |

For each dataset, run the backtest first and compare with `pooled`. A selected
$n > 0$ does not show contagion: shared shocks and rate shifts produce it too.

## Preparing the data

**CSV.** Use the weekly panel format from the README and put the two group
labels in the `Bundesland` and `Sector` columns. For one label, set `Sector` to
a constant. Every group needs one row per week; mark weeks without data as
`missing` (excerpt):

```csv
Bundesland,Sector,week_start,observed_count,observation_status
District A,age 0-4,2024-01-01,3,observed
District A,age 0-4,2024-01-08,,missing
District A,age 5-14,2024-01-01,0,observed
```

**Python.** The model and evaluation functions take any table of weeks x groups
with a weekly date index. Empty cells mark missing weeks. From an event list
with a date and a group per row:

```python
import pandas as pd
from evaluate import backtest_presets, format_table, select_params, summary_rows
from model import forecast_intensity, prob_at_least_one

events = pd.read_csv('data/events.csv', parse_dates=['date'])  # columns: date, group
all_groups = sorted(events['group'].unique())  # better: your full group list
week = events['date'].dt.to_period('W').dt.start_time  # Monday of each week
Y = events.groupby([week, 'group']).size().unstack(fill_value=0)
calendar = pd.date_range(Y.index.min(), Y.index.max(), freq='7D')
Y = Y.reindex(index=calendar, columns=all_groups, fill_value=0).astype(float)

results = backtest_presets(Y, ['pooled', 'unified'], test_weeks=52, select_weeks=52)
print(format_table(summary_rows(results)))

params = select_params(Y, 'unified', select_weeks=52)
p_next = prob_at_least_one(forecast_intensity(Y.to_numpy(), params, horizon=1))[0]
```

Groups without any event in the file must come from `all_groups`, or they are
left out.

## Extending the model with plugins

A plugin is a `ModelInterface` subclass in `plugins/models/` (see the README
for the interface). The framework commands load, score, compare and forecast
plugins:

```sh
python -m framework.scaffold_plugin --id <id>          # 1. start from the template
python -m framework.modular_runner --list-models       # 2. check that it loads
python -m framework.modular_backtest --model pooled --model unified \
    --model <id> --test-window 52 --data <panel.csv> --export-csv   # 3. score
python -m framework.compare_backtests --old output --new output    # 4. compare runs
python -m framework.modular_runner --model <id> --horizon 4 \
    --data <panel.csv> --emit-reports                  # 5. forecast
```

Plugins run through a simpler pipeline than the presets in `forecast.py` and
`evaluate.py`:

| | Presets | Plugins |
| --- | --- | --- |
| Parameter selection | Grid search, re-selected every 4 weeks from earlier weeks | Optional random search, once, before the test weeks |
| Backtest | Last 52 weeks by default | One week ahead with fixed parameters, last 13 weeks by default |
| Scores | Log loss, Brier, ECE, mean forecast vs observed, skill with 95% interval | Log loss, Brier, ECE, skill without interval |
| Reliability tables, plots, scores per segment | Yes | No |
| Reports | Predictions and calibration | Predictions; `calibration.md` still shows the last `forecast.py` run |
| Probability over the horizon | Exact under the model | Combined from the weekly probabilities as if independent |

Skill scores from the two pipelines are not comparable. To compare a plugin
with a preset, run both through `modular_backtest`.

What a plugin receives in `predict_proba(state, context)`:

- `context['Y_hist']`: all weeks before the forecast week, rows indexed by week
  start date, one column per target named `<Bundesland> | <sector>`. Missing
  weeks are empty (NaN).
- `context['step']`: weeks ahead of the first forecast week (0 = first).
- `state`: whatever `fit` returned from the last `--train-window` weeks.

It returns P(at least one event) per column, in column order. To change a
built-in preset instead of starting from zero, subclass its adapter in
`framework/adapters.py` and reuse `self.params()` and `forecast_intensity`, as
in the two examples below.

### Example: extra-Poisson variation

If counts vary more than Poisson allows, the model gives probabilities that
are too high. With a gamma-distributed rate of shape $k$ (negative binomial
counts), $P(\ge 1) = 1 - (1 + \lambda/k)^{-k}$. Smaller $k$ means more
variation; large $k$ gives the Poisson result.

```python
import numpy as np

from framework.adapters import UnifiedAdapter
from framework.base import SearchParam
from model import forecast_intensity


class UnifiedNegBin(UnifiedAdapter):
    """unified intensity with negative binomial counts: P(>=1) = 1 - (1 + lam/k)^-k."""

    id = 'unified_nb'
    name = 'Unified, negative binomial counts'
    defaults = {**UnifiedAdapter.defaults, 'shape': 1.0}

    def get_search_space(self):
        return super().get_search_space() + [
            SearchParam('shape', kind='categorical', values=[0.1, 0.3, 1.0, 3.0])]

    def predict_proba(self, state, context):
        step = int(context.get('step', 0))
        hist = np.asarray(context['Y_hist'], dtype=float)
        lam = forecast_intensity(hist, self.params(), step + 1)[step]
        k = float({**self.defaults, **self.get_params()}['shape'])
        return 1.0 - (1.0 + lam / k) ** -k
```

### Example: spill-over between groups

This adds $\phi$ times last week's mean count of the other targets with the
same first label (for example the same district), similar to the neighbour
term of `hhh4`. Unlike the memory term, it raises the average rate. For weeks
after the first, it reuses the last observed week.

```python
import numpy as np

from framework.adapters import UnifiedAdapter
from framework.base import SearchParam
from model import forecast_intensity, prob_at_least_one


class UnifiedNeighbours(UnifiedAdapter):
    """unified plus phi x last week's mean count of the other targets with the same first label."""

    id = 'unified_neighbours'
    name = 'Unified with spill-over within the first label'
    defaults = {**UnifiedAdapter.defaults, 'phi': 0.1}

    def get_search_space(self):
        return super().get_search_space() + [
            SearchParam('phi', kind='categorical', values=[0.0, 0.05, 0.1, 0.2])]

    def predict_proba(self, state, context):
        step = int(context.get('step', 0))
        hist = context['Y_hist']
        lam = forecast_intensity(hist.to_numpy(dtype=float), self.params(), step + 1)[step]
        group = hist.columns.str.split(' | ', n=1, regex=False).str[0]
        last = hist.iloc[-1].fillna(0.0)
        total = last.groupby(group).transform('sum')
        size = last.groupby(group).transform('size')
        others = ((total - last) / (size - 1).clip(lower=1)).to_numpy()
        phi = float({**self.defaults, **self.get_params()}['phi'])
        return prob_at_least_one(lam + phi * others)
```

### Other extensions

- **Seasonality:** scale the rate by the ratio of the same calendar weeks in
  earlier years to the yearly mean. Week dates come from the index of
  `Y_hist`; this needs several years of data.
- **Covariates** such as population, holidays or campaign dates: load them in
  the plugin from your own file and use only values known before the forecast
  week.
- **Other time steps:** the data loader and the parameter grid assume weeks.
  Daily or monthly data needs changes to `forecast.py` and `model.py`, not
  only a plugin.

### Evaluating extensions

- Score every extension against `pooled` and `unified` on the same data and
  windows, and check ECE as well as log loss.
- `modular_backtest` tunes with random search on at most 3 weeks before the
  test weeks, so the selected parameters are noisy. Fixed, plausible defaults
  or several `--seed` values give a fairer comparison.
- A better score does not prove the mechanism. A spill-over term can improve
  the score because it corrects another misfit, such as a lagging rate.
- Use more than one data period before you rely on an extension.

## References

- Baldwin, A., Gheyas, I., Ioannidis, C., Pym, D. and Williams, J. (2017).
  Contagion in cyber security attacks. *Journal of the Operational Research
  Society*, 68(7), 780-791. https://doi.org/10.1057/jors.2016.37
- Bessy-Roland, Y., Boumezoued, A. and Hillairet, C. (2021). Multivariate
  Hawkes process for cyber insurance. *Annals of Actuarial Science*, 15(1),
  14-39. https://doi.org/10.1017/S1748499520000093
- Clayton, D. and Kaldor, J. (1987). Empirical Bayes estimates of
  age-standardized relative risks for use in disease mapping. *Biometrics*,
  43(3), 671-681. https://doi.org/10.2307/2532003
- Held, L., Höhle, M. and Hofmann, M. (2005). A statistical framework for the
  analysis of multivariate infectious disease surveillance counts.
  *Statistical Modelling*, 5(3), 187-199.
  https://doi.org/10.1191/1471082X05st098oa
- Johnson, S. D. and Bowers, K. J. (2004). The burglary as clue to the
  future: the beginnings of prospective hot-spotting. *European Journal of
  Criminology*, 1(2), 237-255. https://doi.org/10.1177/1477370804041252
- Meyer, S., Held, L. and Höhle, M. (2017). Spatio-temporal analysis of
  epidemic phenomena using the R package surveillance. *Journal of
  Statistical Software*, 77(11), 1-55. https://doi.org/10.18637/jss.v077.i11
- Mohler, G. O., Short, M. B., Brantingham, P. J., Schoenberg, F. P. and
  Tita, G. E. (2011). Self-exciting point process modeling of crime.
  *Journal of the American Statistical Association*, 106(493), 100-108.
  https://doi.org/10.1198/jasa.2011.ap09546
- Porter, M. D. and White, G. (2012). Self-exciting hurdle models for
  terrorist activity. *Annals of Applied Statistics*, 6(1), 106-124.
  https://doi.org/10.1214/11-AOAS513
