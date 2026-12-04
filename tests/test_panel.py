import os
import tempfile
import unittest

import numpy as np
import pandas as pd

import forecast
from evaluate import backtest_presets, cell_log_loss, log_loss, row_losses, skill_ci
from model import Params, forecast_intensity, one_step_intensity, prob_at_least_one, shrunk_rate
from tests.synthetic import hawkes_counts

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEMO = os.path.join(ROOT, 'demo-data')


def write_panel(path, Y: pd.DataFrame, missing=()):
    rows = []
    for week, row in Y.iterrows():
        for label, count in row.items():
            bl, sector = label.split(' | ')
            miss = (week, label) in missing
            rows.append({'Bundesland': bl, 'Sector': sector, 'week_start': week.strftime('%Y-%m-%d'),
                         'observed_count': '' if miss else int(count),
                         'observation_status': 'missing' if miss else 'observed'})
    pd.DataFrame(rows).to_csv(path, index=False)


class PanelInputTests(unittest.TestCase):
    def test_panel_keeps_missing_cells_and_all_targets(self):
        Y = hawkes_counts(T=30, V=6, seed=1)
        Y.iloc[:, 5] = 0.0  # a target that never has an incident
        week, label = Y.index[3], Y.columns[0]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'panel.csv')
            write_panel(path, Y, missing={(week, label)})
            P, n_targets, weeks, _ = forecast.prepare_data(path)
        self.assertEqual((weeks, n_targets), (30, 6))
        self.assertTrue(np.isnan(P.loc[week, label]))
        self.assertEqual(int(P.isna().sum().sum()), 1)
        self.assertIn(Y.columns[5], P.columns)

    def test_incomplete_panel_is_rejected(self):
        Y = hawkes_counts(T=10, V=4, seed=2)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'panel.csv')
            write_panel(path, Y)
            df = pd.read_csv(path)
            df.iloc[:-1].to_csv(path, index=False)
            P, _, _, _ = forecast.prepare_data(path)
        self.assertIsNone(P)


class MissingDataTests(unittest.TestCase):
    def setUp(self):
        self.Y = hawkes_counts(T=80, V=8, seed=3).to_numpy()
        self.Z = self.Y.copy()
        self.Z[40:46, 2] = np.nan
        self.Z[50, :] = np.nan

    def test_rate_excludes_missing_weeks(self):
        m = shrunk_rate(self.Z, 26, 0.0)[60]
        block = self.Z[34:60, 2]
        self.assertAlmostEqual(m[2], np.nansum(block) / np.isfinite(block).sum())

    def test_without_missing_cells_rate_is_the_closed_form(self):
        # m_v = (S_v + kappa * m0) / (W + kappa), m0 = sum(S) / (W * V)
        S = self.Y[34:60].sum(axis=0)
        m0 = S.sum() / (26 * self.Y.shape[1])
        np.testing.assert_allclose(shrunk_rate(self.Y, 26, 4.0)[60], (S + 4.0 * m0) / (26 + 4.0))

    def test_losses_skip_missing_cells(self):
        p = Params(window=26, n=0.4, alpha=0.7, kappa=4.0)
        loss = row_losses(self.Z, [p])[0]
        prob = prob_at_least_one(one_step_intensity(self.Z, p)[:80])
        y = np.where(np.isnan(self.Z), np.nan, (self.Z > 0).astype(float))
        manual = np.nansum(cell_log_loss(y, prob), axis=1)
        np.testing.assert_allclose(loss[26:], manual[26:])
        self.assertEqual(loss[50], 0.0)

    def test_never_observed_target_gets_pooled_rate(self):
        Y = self.Y.copy()
        Y[:, 7] = np.nan
        lam = forecast_intensity(Y, Params(window=26, n=0.0, kappa=4.0), 1)[0]
        m0 = np.nansum(Y[-26:]) / np.isfinite(Y[-26:]).sum()
        self.assertAlmostEqual(lam[7], m0)


class SkillIntervalTests(unittest.TestCase):
    def test_interval_contains_point_and_is_reproducible(self):
        res = backtest_presets(hawkes_counts(T=200, V=30, seed=5), presets=['pooled', 'unified'])
        a = skill_ci(res['unified'], res['pooled'], n_boot=500, seed=1)
        b = skill_ci(res['unified'], res['pooled'], n_boot=500, seed=1)
        self.assertEqual(a, b)
        self.assertLessEqual(a[1], a[0])
        self.assertLessEqual(a[0], a[2])
        self.assertEqual(skill_ci(res['pooled'], res['pooled'], n_boot=50)[0], 0.0)


@unittest.skipUnless(os.path.isdir(DEMO), 'demo dataset not present')
class DemoDatasetTests(unittest.TestCase):
    """Regression checks on the bundled synthetic dataset (complete panel, 224 targets, 156 weeks)."""

    def _panel(self, scenario):
        Y, _, _, _ = forecast.prepare_data(os.path.join(DEMO, 'scenarios', scenario, 'weekly_panel.csv'))
        return Y

    def _truth(self, scenario, Y):
        t = pd.read_csv(os.path.join(DEMO, 'ground_truth', f'{scenario}.csv'))
        t['week_start'] = pd.to_datetime(t['week_start'])
        names = pd.read_csv(os.path.join(DEMO, 'reference', 'regions.csv')).set_index('region_id')['Bundesland']
        parts = t['group_id'].str.split('|', n=1, expand=True)
        t['target'] = parts[0].map(names) + ' | ' + parts[1]
        return t.pivot(index='week_start', columns='target', values='expected_count').loc[Y.index, Y.columns]

    def test_canonical_panel_has_full_catalogue(self):
        Y = self._panel('canonical')
        self.assertEqual(Y.shape, (156, 224))
        self.assertEqual(int(Y.sum().sum()), 742)

    def test_unified_matches_oracle_on_independent_poisson(self):
        Y = self._panel('poisson_independent')
        res = backtest_presets(Y, presets=['pooled', 'unified'])
        oracle = log_loss(res['unified'].labels, prob_at_least_one(self._truth('poisson_independent', Y).to_numpy()[-52:]))
        self.assertLess(res['unified'].metrics()['nll'], oracle * 1.01)

    def test_missing_cells_are_excluded_in_incomplete_variant(self):
        Y = self._panel('incomplete_observations')
        self.assertEqual(int(Y.isna().sum().sum()), 531)
        res = backtest_presets(Y, presets=['pooled', 'unified'])
        self.assertEqual(res['unified'].metrics()['n_predictions'], int(np.isfinite(Y.to_numpy()[-52:]).sum()))


if __name__ == '__main__':
    unittest.main()
