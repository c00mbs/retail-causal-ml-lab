import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from retail_causal_ml_lab.models import (DecisionTreeRegressor,
                                         GradientBoostingRegressor,
                                         RandomForestRegressor, mae, pearson,
                                         r2, rmse)


def make_xy(n=400, seed=0):
    rng = random.Random(seed)
    X, y = [], []
    for _ in range(n):
        a, b = rng.uniform(-3, 3), rng.uniform(-3, 3)
        X.append([a, b, rng.gauss(0, 1)])
        y.append(50 + 12 * a - 7 * b + (25 if a > 0 else 0) + rng.gauss(0, 2))
    return X, y


class TestModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.y = make_xy()
        cls.Xt, cls.yt = make_xy(200, seed=99)

    def test_tree_learns(self):
        tree = DecisionTreeRegressor(max_depth=4, min_samples_leaf=10).fit(self.X, self.y)
        self.assertGreater(r2(self.yt, tree.predict(self.Xt)), 0.7)
        self.assertAlmostEqual(sum(tree.importances_), 1.0, places=6)

    def test_gradient_boosting_beats_mean_and_tree(self):
        gbm = GradientBoostingRegressor(n_estimators=80, learning_rate=0.08).fit(self.X, self.y)
        mean_pred = [sum(self.y) / len(self.y)] * len(self.yt)
        self.assertLess(rmse(self.yt, gbm.predict(self.Xt)), rmse(self.yt, mean_pred) / 2)
        self.assertGreater(r2(self.yt, gbm.predict(self.Xt)), 0.85)
        self.assertLess(gbm.train_loss_[-1], gbm.train_loss_[0])
        self.assertAlmostEqual(sum(gbm.feature_importances()), 1.0, places=6)

    def test_random_forest_learns(self):
        forest = RandomForestRegressor(n_estimators=20, max_depth=7).fit(self.X, self.y)
        self.assertGreater(r2(self.yt, forest.predict(self.Xt)), 0.8)

    def test_determinism(self):
        a = GradientBoostingRegressor(n_estimators=20).fit(self.X, self.y).predict(self.Xt)
        b = GradientBoostingRegressor(n_estimators=20).fit(self.X, self.y).predict(self.Xt)
        self.assertEqual(a, b)

    def test_unfitted_and_invalid(self):
        with self.assertRaises(RuntimeError):
            GradientBoostingRegressor().predict([[1.0]])
        with self.assertRaises(ValueError):
            GradientBoostingRegressor(learning_rate=0)
        with self.assertRaises(ValueError):
            DecisionTreeRegressor().fit([], [])

    def test_metrics(self):
        self.assertEqual(rmse([1, 2], [1, 2]), 0.0)
        self.assertEqual(mae([1, 3], [2, 2]), 1.0)
        self.assertAlmostEqual(pearson([1, 2, 3], [2, 4, 6]), 1.0)
        self.assertAlmostEqual(r2([1, 2, 3], [1, 2, 3]), 1.0)


if __name__ == "__main__":
    unittest.main()
