import json
import os
import tempfile
import unittest

import numpy as np
import pandas as pd

import forecast
from framework.adapters import BUILTIN_ADAPTERS, HybridAdapter
from framework.modular_backtest import build_context, run_backtest
from framework.plugin_loader import discover_and_register_models
from framework import registry
from framework.validators import validate_links, validate_output_structure
from tests.synthetic import hawkes_counts, to_incidents_csv

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class PrepareDataTests(unittest.TestCase):
    def test_weeks_without_incidents_are_kept_as_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'incidents.csv')
            pd.DataFrame({
                'Discovered Date': ['2024-01-03', '2024-01-24', '2024-01-25'],
                'Sector': ['healthcare', 'Financial–Services', None],
                'Bundesland': ['Berlin', 'Bayern', 'Berlin'],
            }).to_csv(path, index=False)
            Y, n_targets, weeks, _ = forecast.prepare_data(path)
        self.assertEqual(weeks, 4)
        self.assertEqual(list(Y.index.strftime('%Y-%m-%d')), ['2024-01-01', '2024-01-08', '2024-01-15', '2024-01-22'])
        self.assertEqual(sorted(Y.columns), ['Bayern | financial-services', 'Berlin | healthcare', 'Berlin | other'])
        self.assertEqual(Y.to_numpy().sum(), 3)
        self.assertEqual(Y.iloc[1:3].to_numpy().sum(), 0)


class EndToEndTests(unittest.TestCase):
    def test_forecast_main_writes_valid_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv = to_incidents_csv(hawkes_counts(T=170, V=24, seed=7), os.path.join(tmp, 'incidents.csv'))
            out = os.path.join(tmp, 'output')
            rc = forecast.main(['--data', csv, '--output-dir', out, '--horizon', '4'])
            self.assertEqual(rc, 0)
            ok, msgs = validate_output_structure(out)
            self.assertTrue(ok, msgs)
            ok, msgs = validate_links(os.path.join(out, 'calibration.md'), base_dir=out)
            self.assertTrue(ok, msgs)
            with open(os.path.join(out, 'predictions.json'), encoding='utf-8') as f:
                pred = json.load(f)
            m = pred['model_forecasts'][0]
            self.assertEqual(m['model_config'], 'unified')
            self.assertEqual(set(m['params']), {'window', 'n', 'alpha', 'beta', 'kappa'})
            probs = np.array(list(m['average_weekly_probabilities_per_target'].values()))
            self.assertTrue(((probs >= 0) & (probs <= 1)).all())
            with open(os.path.join(out, 'predictions.md'), encoding='utf-8') as f:
                rows = [ln for ln in f if ln.startswith('| BL') and '\\|' in ln]
            self.assertTrue(rows)
            for ln in rows:  # target names contain '|', which must be escaped
                self.assertEqual(ln.replace('\\|', '').count('|'), 5, ln)
            with open(os.path.join(out, 'calibration.json'), encoding='utf-8') as f:
                cal = json.load(f)
            self.assertEqual({r['model_config'] for r in cal['summary']},
                             {'pooled', 'baseline', 'contagion', 'hybrid', 'unified'})


class FrameworkTests(unittest.TestCase):
    def test_adapter_prediction_ignores_forecast_week_and_later(self):
        Y = hawkes_counts(T=120, V=10, seed=2)
        model = HybridAdapter()
        t = 90
        p1 = model.predict_proba(model.fit(Y.iloc[t - 26:t]), build_context(Y, t, 26))
        Z = Y.copy()
        Z.iloc[t:] = 5.0
        p2 = model.predict_proba(model.fit(Z.iloc[t - 26:t]), build_context(Z, t, 26))
        np.testing.assert_array_equal(p1, p2)

    def test_modular_backtest_is_reproducible(self):
        Y = hawkes_counts(T=120, V=10, seed=2)
        r1 = run_backtest(HybridAdapter(), Y, 26, 13, opt_budget=5, seed=3)
        r2 = run_backtest(HybridAdapter(), Y, 26, 13, opt_budget=5, seed=3)
        self.assertEqual(r1, r2)
        self.assertTrue(np.isfinite(r1['nll']))

    def test_plugins_and_builtins_register(self):
        for cls in BUILTIN_ADAPTERS:
            registry.register_model(cls)
        discover_and_register_models(os.path.join(SRC, 'plugins', 'models'))
        ids = set(registry.list_models())
        self.assertTrue({'pooled', 'baseline', 'contagion', 'hybrid', 'unified', 'custom_example', 'my_model'} <= ids)


if __name__ == '__main__':
    unittest.main()
