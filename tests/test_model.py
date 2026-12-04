import math
import unittest

import numpy as np

from model import (PRESETS, Params, candidates, excitation_filter, forecast_intensity, horizon_probability,
                   one_step_intensity, prob_at_least_one, shrunk_rate)
from tests.synthetic import hawkes_counts


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.Y = hawkes_counts(T=120, V=12, seed=1).to_numpy()

    def test_forecast_for_week_t_ignores_week_t_and_later(self):
        rng = np.random.default_rng(5)
        for p in (Params(26, 0.5, 0.8, 4.0), Params(8, 0.7, 0.95, math.inf), Params(52, 0.3, 0.0, 0.0)):
            base = one_step_intensity(self.Y, p)
            for t0 in (60, 90, 119):
                Z = self.Y.copy()
                Z[t0:] = rng.poisson(3.0, size=Z[t0:].shape)
                np.testing.assert_array_equal(one_step_intensity(Z, p)[: t0 + 1], base[: t0 + 1])

    def test_excitation_filter_matches_explicit_sum(self):
        alpha, t = 0.7, 50
        G = excitation_filter(self.Y, alpha)
        expected = sum(alpha ** (k - 1) * self.Y[t - k] for k in range(1, t + 1))
        np.testing.assert_allclose(G[t], expected)

    def test_baseline_with_kappa_zero_is_window_mean(self):
        lam = one_step_intensity(self.Y, Params(window=26, n=0.0, kappa=0.0))
        np.testing.assert_allclose(lam[100], self.Y[74:100].mean(axis=0))

    def test_kappa_inf_gives_pooled_rate(self):
        m = shrunk_rate(self.Y, 26, math.inf)
        np.testing.assert_allclose(m[100], np.full(self.Y.shape[1], self.Y[74:100].mean()))

    def test_long_run_forecast_converges_to_rate_estimate(self):
        p = Params(window=26, n=0.6, alpha=0.9, kappa=4.0)
        lam = forecast_intensity(self.Y, p, horizon=600)
        m = shrunk_rate(self.Y, 26, 4.0)[self.Y.shape[0]]
        np.testing.assert_allclose(lam[-1], m, rtol=1e-6)

    def test_first_forecast_week_equals_one_step_intensity(self):
        p = Params(window=26, n=0.5, alpha=0.8, kappa=13.0)
        np.testing.assert_allclose(forecast_intensity(self.Y, p, 1)[0], one_step_intensity(self.Y, p)[-1])

    def test_horizon_probability_matches_simulation(self):
        p = Params(window=26, n=0.6, alpha=0.8, kappa=4.0)
        h, sims = 6, 40000
        exact = horizon_probability(self.Y, p, h)
        lam0 = forecast_intensity(self.Y, p, 1)[0]
        mu = (1 - p.n) * shrunk_rate(self.Y, p.window, p.kappa)[self.Y.shape[0]]
        rng = np.random.default_rng(11)
        H = np.tile(lam0 - mu, (sims, 1))
        any_event = np.zeros_like(H, dtype=bool)
        for _ in range(h):
            y = rng.poisson(mu + H)
            any_event |= y > 0
            H = p.alpha * H + p.beta * y
        np.testing.assert_allclose(any_event.mean(axis=0), exact, atol=0.01)

    def test_horizon_probability_special_cases(self):
        p = Params(window=26, n=0.5, alpha=0.7, kappa=4.0)
        np.testing.assert_allclose(horizon_probability(self.Y, p, 1),
                                   prob_at_least_one(forecast_intensity(self.Y, p, 1)[0]))
        b = Params(window=26, n=0.0, kappa=1.0)
        m = shrunk_rate(self.Y, 26, 1.0)[self.Y.shape[0]]
        np.testing.assert_allclose(horizon_probability(self.Y, b, 13), prob_at_least_one(13 * m))

    def test_presets_are_subsets_of_unified(self):
        unified = set(candidates('unified'))
        for name in PRESETS:
            self.assertTrue(set(candidates(name)) <= unified, name)

    def test_params_validation(self):
        for bad in (dict(n=1.0), dict(alpha=1.0), dict(kappa=-1.0), dict(window=0)):
            with self.assertRaises(ValueError):
                Params(**bad)

    def test_probability_mapping(self):
        np.testing.assert_allclose(prob_at_least_one([0.0, math.log(2)]), [0.0, 0.5])


if __name__ == '__main__':
    unittest.main()
