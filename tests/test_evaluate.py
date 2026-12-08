import json
import math
import unittest

import numpy as np

from evaluate import (PresetForecaster, backtest_models, backtest_presets, brier, ece, format_params, format_table,
                      log_loss, reliability_table, row_losses, select_candidate, select_index, select_params,
                      summary_rows)
from model import Params, candidates, one_step_intensity, prob_at_least_one, shrunk_rate
from tests.synthetic import hawkes_counts, iid_counts


def _skill(results, name):
    base = results['baseline'].metrics()['nll']
    return 100.0 * (base - results[name].metrics()['nll']) / base


class MetricTests(unittest.TestCase):
    def test_metrics_on_simple_inputs(self):
        y = np.array([0, 1, 0, 1])
        self.assertAlmostEqual(log_loss(y, [0.5] * 4), np.log(2))
        self.assertAlmostEqual(brier(y, [0.5] * 4), 0.25)
        self.assertAlmostEqual(ece(y, [0.5] * 4), 0.0)
        self.assertLess(log_loss(y, y), 1e-12)

    def test_format_params_order_and_hidden_keys(self):
        preset = {'refit_week': '2024-01-01', 'window': 26, 'n': 0.3, 'alpha': 0.8, 'beta': 0.06, 'kappa': 'inf'}
        self.assertEqual(format_params(preset), 'window=26, n=0.3, alpha=0.8, kappa=inf')
        plugin = {'shape': 1.0, 'kappa': 4.0, 'refit_week': '2024-01-01', 'bias': 0.01}
        self.assertEqual(format_params(plugin), 'kappa=4.0, bias=0.01, shape=1.0')
        self.assertEqual(format_params({}), '')

    def test_format_table_prints_extra_params(self):
        row = {'model_id': 'm', 'nll': 0.1, 'brier': 0.02, 'ece': 0.001, 'mean_p': 0.02, 'obs_rate': 0.02,
               'skill_vs_reference_percent': None,
               'final_params': json.dumps({'refit_week': '2024-01-01', 'window': 8, 'beta': 0.1, 'shape': 0.3})}
        line = format_table([row]).splitlines()[2]
        self.assertTrue(line.endswith('| window=8, shape=0.3 |'), line)

    def test_reliability_bins_meet_min_count_and_cover_all(self):
        rng = np.random.default_rng(0)
        p = rng.uniform(0, 0.3, 5000)
        y = rng.uniform(size=5000) < p
        table = reliability_table(y, p, n_bins=20, min_count=400)
        self.assertEqual(table['bin_count'].sum(), 5000)
        self.assertTrue((table['bin_count'] >= 400).all())
        self.assertEqual(len(table), 10)  # 20 slices of 250 joined in pairs
        self.assertTrue(table['mean_pred'].is_monotonic_increasing)
        self.assertTrue((table['event_rate_lo95'] <= table['event_rate']).all())
        self.assertEqual(len(reliability_table(y[:300], p[:300], n_bins=20, min_count=400)), 1)


class SelectionTests(unittest.TestCase):
    def test_row_losses_match_one_step_intensity(self):
        Y = hawkes_counts(T=100, V=10, seed=3).to_numpy()
        c = Params(window=26, n=0.4, alpha=0.7, kappa=4.0)
        losses = row_losses(Y, [c])[0]
        p = prob_at_least_one(one_step_intensity(Y, c)[:100])
        y = (Y > 0).astype(float)
        manual = -(y * np.log(p) + (1 - y) * np.log(1 - p)).sum(axis=1)
        np.testing.assert_allclose(losses[26:], manual[26:])
        self.assertTrue(np.isnan(losses[:26]).all())

    def test_preset_forecaster_matches_row_losses(self):
        frame = hawkes_counts(T=120, V=12, seed=5)
        cands = [Params(26, 0.4, 0.7, 4.0), Params(8, 0.0, 0.0, math.inf), Params(52, 0.3, 0.95, 0.0)]
        default = row_losses(frame.to_numpy(), cands)
        np.testing.assert_array_equal(row_losses(frame, cands, PresetForecaster()), default)
        np.testing.assert_array_equal(row_losses(frame.to_numpy(), cands, PresetForecaster()), default)

    def test_preset_forecaster_matches_one_step_intensity(self):
        Y = hawkes_counts(T=120, V=12, seed=6).to_numpy()
        f, cache = PresetForecaster(), {}
        for c in (Params(26, 0.4, 0.7, 4.0), Params(26, 0.0, 0.0, 4.0), Params(8, 0.6, 0.0, math.inf)):
            np.testing.assert_array_equal(f.intensity(Y, c, cache), one_step_intensity(Y, c))
        # the cached rate arrays are not modified by the nan rows set for each candidate
        np.testing.assert_array_equal(cache[('rate', 26, 4.0)][26:], shrunk_rate(Y, 26, 4.0)[26:])

    def test_cache_not_shared_between_data(self):
        class Recorder(PresetForecaster):
            def __init__(self):
                self.calls = []

            def proba(self, Y, cand, cache):
                self.calls.append((Y, cache))  # keep references so ids stay unique
                return super().proba(Y, cand, cache)

        f = Recorder()
        A = hawkes_counts(T=80, V=5, seed=1).to_numpy()
        B = hawkes_counts(T=80, V=5, seed=2).to_numpy()
        cands = [Params(8, 0.3, 0.5, 1.0), Params(8, 0.5, 0.5, 1.0)]
        la, lb = row_losses(A, cands, f), row_losses(B, cands, f)
        caches = {}
        for data, cache in f.calls:
            caches.setdefault(id(cache), set()).add(id(data))
        self.assertEqual(len(caches), 2)  # one cache per call, shared by its candidates
        self.assertTrue(all(len(ids) == 1 for ids in caches.values()))
        np.testing.assert_array_equal(la, row_losses(A, cands))
        np.testing.assert_array_equal(lb, row_losses(B, cands))

    def test_select_index_skips_candidates_without_history(self):
        Y = iid_counts(T=80, V=5, seed=0).to_numpy()
        cands = [Params(window=52), Params(window=8)]
        losses = row_losses(Y, cands)
        self.assertEqual(select_index(losses, 20, 40), 1)
        with self.assertRaises(ValueError):
            select_index(losses[:1], 20, 40)


class BacktestTests(unittest.TestCase):
    def test_no_spurious_skill_without_clustering(self):
        # a forecast that sees the week it scores would show large skill on data like this
        for seed in (0, 1, 2):
            res = backtest_presets(iid_counts(T=260, V=60, seed=seed), test_weeks=52, select_weeks=52)
            self.assertLess(abs(_skill(res, 'unified')), 6.0, seed)
            ns = [h['n'] for h in res['unified'].params_history]
            self.assertLessEqual(np.median(ns), 0.3, seed)

    def test_detects_self_excitation(self):
        for seed in (0, 1, 2):
            res = backtest_presets(hawkes_counts(T=260, V=60, n=0.5, alpha=0.8, seed=seed),
                                   test_weeks=52, select_weeks=52)
            self.assertGreater(_skill(res, 'unified'), 4.0, seed)
            n_med = np.median([h['n'] for h in res['unified'].params_history])
            self.assertTrue(0.3 <= n_med <= 0.8, (seed, n_med))

    def test_backtest_shapes_and_bounds(self):
        Y = hawkes_counts(T=200, V=20, seed=4)
        res = backtest_presets(Y, presets=['baseline', 'unified'], test_weeks=30, select_weeks=40, refit_every=5)
        r = res['unified']
        self.assertEqual(r.preds.shape, (30, 20))
        self.assertEqual(len(r.params_history), 6)
        self.assertTrue(((r.preds >= 0) & (r.preds <= 1)).all())

    def test_backtest_models_matches_backtest_presets(self):
        Y = hawkes_counts(T=160, V=15, seed=8)
        names = ['pooled', 'baseline', 'contagion', 'hybrid', 'unified']
        ref = backtest_presets(Y, names, test_weeks=30, select_weeks=40, refit_every=4)

        class Separate(PresetForecaster):
            """not a plain PresetForecaster, so its losses are computed separately from the shared matrix"""

        for f in (PresetForecaster(), Separate()):
            res = backtest_models(Y, {n: (f, candidates(n)) for n in names[1:]},
                                  test_weeks=30, select_weeks=40, refit_every=4)
            self.assertEqual(list(res), names)  # pooled added first
            for n in names:
                np.testing.assert_array_equal(res[n].preds, ref[n].preds)
                self.assertEqual(res[n].params_history, ref[n].params_history)
            self.assertEqual(summary_rows(res), summary_rows(ref))

    def test_select_candidate_matches_select_params(self):
        Y = hawkes_counts(T=150, V=20, seed=2)
        for preset in ('pooled', 'hybrid', 'unified'):
            self.assertEqual(select_candidate(Y, candidates(preset), 52), select_params(Y, preset, 52))

    def test_too_little_data_raises(self):
        with self.assertRaises(ValueError):
            backtest_presets(iid_counts(T=60, V=5), test_weeks=52, select_weeks=52)

    def test_select_params_returns_preset_member(self):
        p = select_params(hawkes_counts(T=150, V=20, seed=2), 'contagion', select_weeks=52)
        self.assertIn(p, candidates('contagion'))


if __name__ == '__main__':
    unittest.main()
