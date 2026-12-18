import unittest

import numpy as np
import pandas as pd

from research import HORIZON, build_panel, qlike, upper_forecasts


class ForecastTimingTests(unittest.TestCase):
    def test_realized_variance_excludes_forecast_day(self):
        days = pd.bdate_range("2024-01-01", periods=75)
        prices = pd.Series(np.exp(np.cumsum(np.linspace(-.01, .02, len(days)))), index=days)
        vix = pd.DataFrame({"VIX": 20., "VIX9D": 21., "VIX3M": 19.}, index=days)
        date = days[25]
        panel = build_panel(prices, vix)
        next_returns = np.log(prices).diff().loc[days[26]:days[25 + HORIZON]]
        self.assertAlmostEqual(panel.loc[date, "actual"], 252 * next_returns.pow(2).mean())
        self.assertEqual(panel.loc[date, "label_available"], days[25 + HORIZON])

    def test_upper_calibration_uses_only_matured_outcomes(self):
        days = pd.bdate_range("2024-01-01", periods=12)
        labels = pd.bdate_range("2024-01-01", periods=15)[3:]
        f = pd.DataFrame({"model": 1.0, "actual": np.arange(1., 13.),
                          "label_available": labels}, index=days)
        change = f.copy()
        change.loc[days[5]:, "actual"] = 1e5
        base = upper_forecasts(f, "model", window=3)
        perturbed = upper_forecasts(change, "model", window=3)
        self.assertTrue(np.isnan(base[4]))
        self.assertEqual(base[7], 5.0)
        self.assertEqual(perturbed[7], base[7])
        self.assertGreater(perturbed[8], base[8])

    def test_qlike_minimum_matches_realized_variance(self):
        self.assertEqual(qlike(0.04, 0.04), 0.0)
        self.assertGreater(qlike(0.04, 0.02), 0.0)

    def test_recency_weights_are_assigned_before_sorting_matured_residuals(self):
        days = pd.bdate_range("2024-01-01", periods=7)
        f = pd.DataFrame({"model": 1.0, "actual": [8., 2., 1., 5., 1000., 1., 1.],
                          "label_available": days + pd.offsets.BDay(2)}, index=days)
        bounds = upper_forecasts(f, "model", window=4, level=.5, half_life=1)
        self.assertTrue(np.isnan(bounds[4]))
        self.assertEqual(bounds[5], 5.0)
        self.assertEqual(bounds[6], 1000.0)


if __name__ == "__main__":
    unittest.main()
