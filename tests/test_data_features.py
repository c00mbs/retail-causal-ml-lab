import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from retail_causal_ml_lab.data import (FEATURE_NAMES, PanelConfig,
                                       generate_panel, split_rows, summarize,
                                       true_tau)
from retail_causal_ml_lab.features import (ALL_FEATURE_NAMES, StandardScaler,
                                           design_matrix, feature_summary)


class TestData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = generate_panel(PanelConfig(n_stores=12, n_weeks=20, seed=3))

    def test_shape_and_labels(self):
        self.assertEqual(len(self.rows), 240)
        s = summarize(self.rows)
        self.assertEqual(s["n_stores"], 12)
        self.assertTrue(0 < s["treated_share"] < 1)
        self.assertGreater(s["true_ate"], 0)

    def test_deterministic(self):
        again = generate_panel(PanelConfig(n_stores=12, n_weeks=20, seed=3))
        self.assertEqual([r.sales for r in self.rows], [r.sales for r in again])

    def test_confounding_naive_exceeds_true(self):
        rows = generate_panel(PanelConfig(n_stores=40, n_weeks=40, seed=5))
        s = summarize(rows)
        # Promotions are targeted at busier/value stores: naive diff is biased up.
        self.assertGreater(s["naive_diff_in_means"], s["true_ate"])

    def test_tau_heterogeneity_direction(self):
        value = true_tau("value", 11, 12, 0, 1)
        premium = true_tau("premium", 5, 29, 1, 0)
        self.assertGreater(value, premium)
        self.assertGreater(true_tau("value", 11, 12, 0, 0),
                           true_tau("value", 11, 12, 1, 0))

    def test_invalid_config(self):
        with self.assertRaises(ValueError):
            generate_panel(PanelConfig(n_stores=1))

    def test_split_disjoint_and_complete(self):
        a, b, c = split_rows(self.rows)
        ids = [id(r) for r in a + b + c]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(ids), len(self.rows))
        with self.assertRaises(ValueError):
            split_rows(self.rows, fractions=(0.5, 0.5, 0.5))


class TestFeatures(unittest.TestCase):
    def test_design_matrix_width(self):
        rows = generate_panel(PanelConfig(n_stores=6, n_weeks=10, seed=1))
        X = design_matrix(rows)
        self.assertEqual(len(X[0]), len(ALL_FEATURE_NAMES))
        self.assertEqual(len(FEATURE_NAMES), 12)
        self.assertEqual(len(feature_summary(rows)), len(ALL_FEATURE_NAMES))

    def test_scaler_train_only_semantics(self):
        scaler = StandardScaler().fit([[0.0], [2.0]])
        self.assertEqual(scaler.transform([[1.0]]), [[0.0]])
        with self.assertRaises(RuntimeError):
            StandardScaler().transform([[1.0]])


if __name__ == "__main__":
    unittest.main()
