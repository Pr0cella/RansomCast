"""ModelInterface defaults, preset adapters, ModelForecaster, check_model and plugin loading."""

import dataclasses
import math
import os
import tempfile
import textwrap
import unittest
import warnings

import numpy as np

from evaluate import backtest_models, backtest_presets
from framework import registry
from framework.adapters import PooledAdapter, UnifiedAdapter
from framework.base import ModelInterface, SearchParam
from framework.forecaster import ModelCheckError, ModelForecaster, check_model
from framework.plugin_loader import discover_and_register_models
from model import Params, candidates, horizon_probability, prob_at_least_one
from tests.synthetic import hawkes_counts

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# --- test plugins -------------------------------------------------------------

class RateModel(ModelInterface):
    """Mean of the train window per target, scaled by `scale`; uses only the defaults of the interface."""
    id = 'test_rate'
    name = 'Test rate'
    version = '0'
    train_window = 12

    def get_search_space(self):
        return [SearchParam('scale', kind='categorical', values=[0.5, 1.0, 2.0])]

    def fit(self, train_df):
        lam = train_df.mean(axis=0).fillna(0.0).to_numpy()
        return {'lam': lam}

    def predict_proba(self, state, context):
        return prob_at_least_one(state['lam'] * float(self.get_params().get('scale', 1.0)))


class LeakyModel(RateModel):
    """Vectorized one_step_proba that uses the week it forecasts."""
    id = 'test_leaky'

    def one_step_proba(self, Y, labels=None, cache=None):
        v = np.nan_to_num(Y.to_numpy(dtype=float))
        out = np.full((v.shape[0] + 1, v.shape[1]), 0.05)
        out[: v.shape[0]] = np.clip(0.02 + 0.3 * v, 0.0, 0.99)
        out[: self.min_history()] = np.nan
        return out


class MemoModel(RateModel):
    """Remembers its first result on self (hidden state)."""
    id = 'test_memo'

    def one_step_proba(self, Y, labels=None, cache=None):
        if not hasattr(self, '_memo'):
            self._memo = super().one_step_proba(Y, labels, cache)
        return self._memo


class CounterModel(RateModel):
    """Changes its output with every call (hidden state)."""
    id = 'test_counter'

    def one_step_proba(self, Y, labels=None, cache=None):
        self._calls = getattr(self, '_calls', 0) + 1
        return np.clip(super().one_step_proba(Y, labels, cache) + 0.001 * self._calls, 0.0, 1.0)


class BadShapeModel(RateModel):
    id = 'test_bad_shape'

    def one_step_proba(self, Y, labels=None, cache=None):
        return super().one_step_proba(Y, labels, cache)[:-1]


class OutOfRangeModel(RateModel):
    id = 'test_out_of_range'

    def predict_proba(self, state, context):
        return super().predict_proba(state, context) + 1.5


class NanModel(RateModel):
    """nan for targets without observed weeks in the train window."""
    id = 'test_nan'

    def fit(self, train_df):
        return {'lam': train_df.mean(axis=0).to_numpy()}


class WindowLeakModel(RateModel):
    """Leaks only for the largest window, the last candidate."""
    id = 'test_window_leak'

    def get_search_space(self):
        return [SearchParam('window', kind='categorical', values=[8, 26, 52])]

    def min_history(self):
        return int(self.get_params().get('window', 26))

    def one_step_proba(self, Y, labels=None, cache=None):
        if self.min_history() == 52:
            return LeakyModel.one_step_proba(self, Y, labels, cache)
        return super().one_step_proba(Y, labels, cache)


# --- tests ----------------------------------------------------------------------

class InterfaceDefaultTests(unittest.TestCase):
    def test_default_candidates(self):
        m = RateModel()
        m.set_params(scale=1.0, other='kept')
        self.assertEqual(m.candidates(), [{'scale': s, 'other': 'kept'} for s in (0.5, 1.0, 2.0)])

        class Grid(RateModel):
            def get_search_space(self):
                return [SearchParam('a', kind='int', low=1, high=3),
                        SearchParam('b', kind='float', low=-0.05, high=0.05, step=0.01),
                        SearchParam('c', kind='categorical', values=['x', 'y'])]

        full = Grid().candidates()
        self.assertEqual(len(full), 3 * 11 * 2)
        # product order: the last parameter varies fastest
        self.assertEqual([c['b'] for c in full[:12:2]], [-0.05, -0.04, -0.03, -0.02, -0.01, 0.0])
        self.assertEqual([c['c'] for c in full[:3]], ['x', 'y', 'x'])
        sub = Grid().candidates(max_candidates=10, seed=3)
        self.assertEqual(len(sub), 10)
        self.assertEqual(sub, Grid().candidates(max_candidates=10, seed=3))
        self.assertTrue(all(c in full for c in sub))
        self.assertEqual(sub, [c for c in full if c in sub])  # product order kept

        class Continuous(RateModel):
            def get_search_space(self):
                return [SearchParam('s', kind='float', low=0.0, high=1.0)]

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            c1 = Continuous().candidates(seed=1)
        self.assertTrue(caught)
        self.assertEqual(len(c1), 10)
        self.assertEqual(c1, Continuous().candidates(seed=1))

        class NoSpace(RateModel):
            def get_search_space(self):
                return []

        n = NoSpace()
        n.set_params(scale=2.0)
        self.assertEqual(n.candidates(), [{'scale': 2.0}])

    def test_replace_params_no_carry_over(self):
        m = RateModel()
        m.set_params(a=1, b=2)
        m.replace_params({'a': 3})
        self.assertEqual(m.get_params(), {'a': 3})
        f = ModelForecaster(RateModel())
        self.assertEqual(f.describe({'scale': 2.0, 'extra': 1}), {'scale': 2.0, 'extra': 1})
        self.assertEqual(f.describe({'scale': math.inf}), {'scale': 'inf'})

    def test_default_loop_rows(self):
        Y = hawkes_counts(T=60, V=4, seed=1)
        p = RateModel().one_step_proba(Y)
        self.assertEqual(p.shape, (61, 4))
        self.assertTrue(np.isnan(p[:12]).all())
        manual = prob_at_least_one(Y.iloc[48:60].mean(axis=0).to_numpy())
        np.testing.assert_allclose(p[60], manual)


class PresetAdapterTests(unittest.TestCase):
    def setUp(self):
        self.Y = hawkes_counts(T=140, V=12, seed=4)

    def test_candidates_follow_model_grid(self):
        cands = UnifiedAdapter().candidates(max_candidates=5)
        self.assertEqual(cands, [dataclasses.asdict(p) for p in candidates('unified')])
        self.assertEqual(len(cands), 1026)

    def test_default_loop_equals_vectorized_unified(self):
        for cand in (Params(26, 0.4, 0.7, 4.0), Params(8, 0.0, 0.0, math.inf), Params(52, 0.6, 0.95, 0.0)):
            a = UnifiedAdapter()
            a.replace_params(dataclasses.asdict(cand))
            vectorized = a.one_step_proba(self.Y, cache={})
            loop = ModelInterface.one_step_proba(a, self.Y)
            np.testing.assert_array_equal(loop, vectorized)
            self.assertTrue(np.isnan(vectorized[: cand.window]).all())

    def test_describe_params_matches_preset_path(self):
        a = UnifiedAdapter()
        a.replace_params(dataclasses.asdict(Params(26, 0.3, 0.8, math.inf)))
        self.assertEqual(a.describe_params(), Params(26, 0.3, 0.8, math.inf).as_dict())
        a.set_params(shape=0.3)
        self.assertEqual(a.describe_params()['shape'], 0.3)

    def test_horizon_proba_preset_exact(self):
        a = UnifiedAdapter()
        a.replace_params(dataclasses.asdict(Params(26, 0.5, 0.8, 4.0)))
        np.testing.assert_array_equal(a.horizon_proba(self.Y, 13),
                                      horizon_probability(self.Y.to_numpy(), Params(26, 0.5, 0.8, 4.0), 13))

    def test_model_forecaster_backtest_equals_preset(self):
        ref = backtest_presets(self.Y, ['pooled', 'unified'], test_weeks=30, select_weeks=40)
        res = backtest_models(self.Y, {'unified': (ModelForecaster(UnifiedAdapter()), UnifiedAdapter().candidates())},
                              test_weeks=30, select_weeks=40)
        np.testing.assert_array_equal(res['unified'].preds, ref['unified'].preds)
        self.assertEqual(res['unified'].params_history, ref['unified'].params_history)


class ModelForecasterTests(unittest.TestCase):
    def test_plugin_forecast_multi_week(self):
        calls = []

        class Recording(RateModel):
            def fit(self, train_df):
                calls.append(('fit', len(train_df)))
                return super().fit(train_df)

            def predict_proba(self, state, context):
                calls.append(('predict', context['step'], len(context['Y_hist'])))
                return super().predict_proba(state, context)

        Y = hawkes_counts(T=50, V=3, seed=2)
        weekly, horizon = ModelForecaster(Recording()).forecast(Y, {'scale': 1.0}, 4)
        self.assertEqual(weekly.shape, (4, 3))
        self.assertIsNone(horizon)
        self.assertEqual(calls, [('fit', 12)] + [('predict', s, 50) for s in range(4)])

    def test_labels_must_match_columns(self):
        Y = hawkes_counts(T=50, V=3, seed=2)
        import pandas as pd
        good = pd.DataFrame({'a': ['x'] * 3}, index=Y.columns)
        ModelForecaster(RateModel(), good).proba(Y, {'scale': 1.0}, {})
        with self.assertRaises(ValueError):
            ModelForecaster(RateModel(), good.iloc[::-1]).proba(Y, {'scale': 1.0}, {})

    def test_legacy_plugins_run(self):
        Y = hawkes_counts(T=120, V=6, seed=3)
        for fname in ('example_custom.py', 'my_model.py'):
            classes = discover_and_register_models(os.path.join(SRC, 'plugins', 'models'))
            for cls in classes:
                if cls.__module__ == 'plugin_' + fname[:-3]:
                    m = cls(horizon_weeks=1)
                    res = backtest_models(Y, {cls.id: (ModelForecaster(m), m.candidates())},
                                          test_weeks=20, select_weeks=30)
                    self.assertTrue(np.isfinite(res[cls.id].metrics()['nll']))


class CheckModelTests(unittest.TestCase):
    def setUp(self):
        self.Y = hawkes_counts(T=120, V=6, seed=5)

    def test_accepts_presets_and_plain_plugins(self):
        check_model(UnifiedAdapter, self.Y)
        check_model(PooledAdapter, self.Y)
        self.assertEqual(len(check_model(RateModel, self.Y)), 3)  # default {}, first and last candidate

    def test_rejects_lookahead(self):
        with self.assertRaisesRegex(ModelCheckError, 'lookahead'):
            check_model(LeakyModel, self.Y)

    def test_rejects_hidden_state(self):
        for cls in (MemoModel, CounterModel):
            with self.assertRaisesRegex(ModelCheckError, 'state', msg=cls.id):
                check_model(cls, self.Y)

    def test_rejects_bad_output(self):
        with self.assertRaisesRegex(ModelCheckError, 'shape'):
            check_model(BadShapeModel, self.Y)
        with self.assertRaisesRegex(ModelCheckError, 'range'):
            check_model(OutOfRangeModel, self.Y)

    def test_checks_extreme_candidates(self):
        with self.assertRaisesRegex(ModelCheckError, r"lookahead.*'window': 52"):
            check_model(WindowLeakModel, self.Y)

    def test_unobserved_target(self):
        Y = self.Y.copy()
        Y.iloc[:, 2] = np.nan  # never observed
        check_model(UnifiedAdapter, Y)  # presets fall back to the pooled rate
        a = UnifiedAdapter()
        self.assertTrue(np.isfinite(a.one_step_proba(Y, cache={})[26:, 2]).all())
        with self.assertRaisesRegex(ModelCheckError, 'range'):
            check_model(NanModel, Y)

    def test_all_missing_window_allowed(self):
        Y = self.Y.copy()
        Y.iloc[40:70] = np.nan  # every target missing for longer than the train window
        check_model(RateModel, Y, cands=[{'scale': 1.0}])


class PluginLoaderTests(unittest.TestCase):
    def test_registers_only_local_classes(self):
        source = textwrap.dedent('''
            from framework.adapters import UnifiedAdapter


            class ReservedId(UnifiedAdapter):
                id = 'unified'


            class Extended(UnifiedAdapter):
                id = 'test_extended'
        ''')
        before = registry.get_model('unified') if 'unified' in registry.list_models() else None
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, 'ext.py'), 'w', encoding='utf-8') as f:
                f.write(source)
            found = discover_and_register_models(tmp)
        self.assertEqual([c.id for c in found], ['test_extended'])
        if before is not None:
            self.assertIs(registry.get_model('unified'), before)


if __name__ == '__main__':
    unittest.main()
