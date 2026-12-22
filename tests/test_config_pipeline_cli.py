import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from retail_causal_ml_lab.cli import main as cli_main
from retail_causal_ml_lab.config import LabConfig
from retail_causal_ml_lab.pipeline import run_pipeline

SMALL = LabConfig(n_stores=18, n_weeks=24, n_estimators=30)


class TestConfig(unittest.TestCase):
    def test_defaults_valid_and_roundtrip(self):
        cfg = LabConfig()
        self.assertEqual(LabConfig.from_dict(cfg.to_dict()), cfg)

    def test_unknown_and_invalid_keys_rejected(self):
        with self.assertRaises(ValueError):
            LabConfig.from_dict({"nope": 1})
        with self.assertRaises(ValueError):
            LabConfig.from_dict({"learning_rate": 5})
        with self.assertRaises(ValueError):
            LabConfig(n_stores=1).validate()

    def test_from_json(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "c.json"
            p.write_text(json.dumps({"n_stores": 20}))
            self.assertEqual(LabConfig.from_json(p).n_stores, 20)


class TestPipelineAndCli(unittest.TestCase):
    def test_pipeline_report_is_complete_and_labeled(self):
        report = run_pipeline(SMALL)
        for key in ("data_summary", "prediction", "causal_uplift", "conformal",
                    "drift_same_regime_top5", "drift_shifted_regime_top5",
                    "decision", "report_sha256"):
            self.assertIn(key, report)
        self.assertIn("SYNTHETIC", report["data_label"])
        self.assertLess(report["prediction"]["gradient_boosting"]["rmse"],
                        report["prediction"]["baseline_mean_rmse"])

    def test_pipeline_deterministic_hash(self):
        self.assertEqual(run_pipeline(SMALL)["report_sha256"],
                         run_pipeline(SMALL)["report_sha256"])

    def test_cli_summary(self):
        self.assertEqual(cli_main(["summary"]), 0)


if __name__ == "__main__":
    unittest.main()
