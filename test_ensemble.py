import unittest
import numpy as np
import pandas as pd
from ensemble import ensemble, VIX, HAR


class EnsembleTests(unittest.TestCase):
    def setUp(self):
        idx = pd.bdate_range('2024-01-01', periods=12)
        self.predictions = pd.DataFrame({'actual': 1., VIX: 1., HAR: 4.,
                                        'label_available': idx + pd.offsets.BDay(2)}, index=idx)

    def test_exact_maturity_and_window(self):
        baseline = ensemble(self.predictions, window=3)
        self.assertTrue(baseline['vix_weight'].iloc[:4].isna().all())
        self.assertGreater(baseline['vix_weight'].iloc[4], .5)
        changed = self.predictions.copy()
        changed.iloc[3:, changed.columns.get_loc('actual')] = 4.
        revised = ensemble(changed, window=3)
        self.assertEqual(revised['vix_weight'].iloc[4], baseline['vix_weight'].iloc[4])
        self.assertLess(revised['vix_weight'].iloc[5], baseline['vix_weight'].iloc[5])

    def test_convex_log_blend_and_equal_inputs(self):
        result = ensemble(self.predictions, window=3)
        self.assertTrue(result['vix_weight'].dropna().between(0, 1).all())
        self.assertTrue(result['adaptive_log_blend'].dropna().between(1, 4).all())
        same = self.predictions.assign(**{HAR: 1.})
        np.testing.assert_allclose(ensemble(same, window=3)['adaptive_log_blend'].dropna(), 1.)
        np.testing.assert_allclose(ensemble(same, window=3)['vix_weight'].dropna(), .5)

    def test_reject_invalid_forward_label(self):
        data = self.predictions.copy()
        data.iloc[0, data.columns.get_loc('label_available')] = data.index[0]
        with self.assertRaises(ValueError):
            ensemble(data, window=3)


if __name__ == '__main__':
    unittest.main()
