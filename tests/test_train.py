import unittest

import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import train


class TrainingTests(unittest.TestCase):
    def test_group_split_is_exhaustive_disjoint_and_repeatable(self):
        groups = np.repeat(np.arange(20), np.arange(1, 21))
        parts = train.split_indices(groups)
        np.testing.assert_array_equal(np.sort(np.concatenate(parts)), np.arange(len(groups)))
        self.assertEqual([len(set(groups[indices])) for indices in parts], [12, 4, 4])
        for i, indices in enumerate(parts):
            for other in parts[i + 1 :]:
                self.assertTrue(set(groups[indices]).isdisjoint(groups[other]))
        for current, repeated in zip(parts, train.split_indices(groups), strict=True):
            np.testing.assert_array_equal(current, repeated)

    def test_candidates_use_independent_unfitted_preprocessors(self):
        models = dict(train.candidates())
        baseline = models["median"]
        regressions = [m for name, m in models.items() if name.startswith("ridge-")]
        self.assertIsInstance(baseline, Pipeline)
        self.assertIsInstance(baseline[0], DummyRegressor)
        self.assertEqual(baseline[0].strategy, "median")
        self.assertGreaterEqual(len(regressions), 2)
        self.assertEqual(len({id(model[0]) for model in regressions}), len(regressions))
        for model in regressions:
            self.assertIsInstance(model[0], StandardScaler)
            self.assertFalse(hasattr(model[0], "mean_"))
            self.assertIsInstance(model[1], Ridge)
        self.assertEqual(len({model[1].alpha for model in regressions}), len(regressions))

    def test_metrics_use_rubles_and_percent(self):
        result = train.scores([100, 200], [90, 240])
        self.assertAlmostEqual(result["mae_rub"], 25)
        self.assertAlmostEqual(result["mape_pct"], 15)
