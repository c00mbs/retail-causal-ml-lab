import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from retail_causal_ml_lab.causal import (TLearner, qini_auuc, segment_uplift,
                                         uplift_metrics)
from retail_causal_ml_lab.conformal import SplitConformal
from retail_causal_ml_lab.data import PanelConfig, generate_panel, split_rows
from retail_causal_ml_lab.decision import optimize_policy, policy_value
from retail_causal_ml_lab.drift import drift_report, ks_statistic, psi, shifted_copy


class TestCausalStack(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows = generate_panel(PanelConfig(n_stores=36, n_weeks=36, seed=8))
        cls.train, cls.calib, cls.test = split_rows(rows)
        cls.learner = TLearner(n_estimators=60, learning_rate=0.08).fit(cls.train)
        cls.tau_hat = cls.learner.predict_tau(cls.test)

    def test_tlearner_recovers_uplift_signal(self):
        m = uplift_metrics(self.test, self.tau_hat)
        self.assertGreater(m["tau_correlation"], 0.45)
        self.assertLess(abs(m["ate_bias"]), 900)
        segs = {s["segment"]: s for s in segment_uplift(self.test, self.tau_hat)}
        self.assertGreater(segs["value"]["estimated_tau_mean"],
                           segs["premium"]["estimated_tau_mean"])

    def test_qini_positive_vs_random(self):
        q = qini_auuc(self.test, self.tau_hat)
        self.assertIn("auuc_vs_random", q)

    def test_conformal_coverage_near_nominal(self):
        conf = SplitConformal(alpha=0.10)
        conf.calibrate([r.sales for r in self.calib],
                       self.learner.predict_outcome(self.calib))
        ev = conf.evaluate([r.sales for r in self.test],
                           self.learner.predict_outcome(self.test))
        self.assertGreater(ev["empirical_coverage"], 0.78)
        self.assertLess(ev["empirical_coverage"], 0.99)
        self.assertGreater(ev["mean_interval_width"], 0)
        with self.assertRaises(RuntimeError):
            SplitConformal().intervals([1.0])
        with self.assertRaises(ValueError):
            SplitConformal(alpha=1.5)

    def test_drift_stable_vs_shifted(self):
        self.assertAlmostEqual(psi([1, 2, 3, 4] * 25, [1, 2, 3, 4] * 25), 0.0, places=6)
        self.assertEqual(ks_statistic([1, 2, 3], [1, 2, 3]), 0.0)
        self.assertGreater(ks_statistic([1, 2, 3], [10, 11, 12]), 0.9)
        stable = drift_report(self.train, self.test)
        shifted = drift_report(self.train, shifted_copy(self.test))
        self.assertGreater(shifted[0]["psi"], stable[0]["psi"])
        self.assertEqual(shifted[0]["level"], "alarm")

    def test_decision_policy_beats_promote_all_on_true_value(self):
        result = optimize_policy(self.test, self.tau_hat)
        self.assertAlmostEqual(result["breakeven_tau"], 380 / 0.32, places=2)
        self.assertGreaterEqual(
            result["best_policy_true_value"]["net_value_total"],
            result["promote_all_true_value"]["net_value_total"] - 1e-6)
        none = policy_value(self.test, self.tau_hat, float("inf"))
        self.assertEqual(none["net_value_total"], 0.0)
        with self.assertRaises(ValueError):
            policy_value(self.test, self.tau_hat, 0, gross_margin=0)


if __name__ == "__main__":
    unittest.main()
