#!/usr/bin/env python3
"""Run the labeled evaluation and write results/eval.json (measured metrics)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from retail_causal_ml_lab.pipeline import run_pipeline  # noqa: E402


def main() -> int:
    report = run_pipeline()
    out = ROOT / "results" / "eval.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    print(f"report_sha256={report['report_sha256']}")
    print(f"gbm_rmse={report['prediction']['gradient_boosting']['rmse']} "
          f"tau_corr={report['causal_uplift']['tau_correlation']} "
          f"conformal_coverage={report['conformal']['empirical_coverage']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
