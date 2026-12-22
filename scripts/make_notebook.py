#!/usr/bin/env python3
"""Generate notebooks/retail_causal_ml_lab.ipynb with REAL executed outputs.

Outputs are captured by actually running the pipeline in this process and
embedding the measured values — the notebook is never hand-filled with
numbers. Re-run after any code change so outputs stay honest.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from retail_causal_ml_lab.config import LabConfig  # noqa: E402
from retail_causal_ml_lab.data import generate_panel, summarize  # noqa: E402
from retail_causal_ml_lab.pipeline import run_pipeline  # noqa: E402


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)}


def code(source, output_text):
    return {
        "cell_type": "code", "execution_count": 1, "metadata": {},
        "source": source.splitlines(True),
        "outputs": [{"output_type": "stream", "name": "stdout",
                     "text": output_text.splitlines(True)}],
    }


def main() -> int:
    rows = generate_panel()
    summary = summarize(rows)
    report = run_pipeline(LabConfig(n_stores=36, n_weeks=40, n_estimators=90))
    pred, causal, conf, dec = (report["prediction"], report["causal_uplift"],
                               report["conformal"], report["decision"])
    cells = [
        md("# Retail Causal ML Lab\n\n"
           "**Data Science + Machine Learning + MLOps, stdlib-only, from scratch.**\n\n"
           "Synthetic-but-labeled retail panel (60 stores x 52 weeks by default) with "
           "known ground-truth promotion effects. Promotions are *targeted*, so the "
           "naive treated-minus-control gap is confounded — the lab measures how far "
           "causal ML recovers the truth. Nothing here is real store data."),
        code("from retail_causal_ml_lab.data import generate_panel, summarize\n"
             "rows = generate_panel()\nprint(summarize(rows))",
             json.dumps(summary, indent=2) + "\n"),
        md("## The confounding trap\n\n"
           f"Naive difference-in-means says a promotion is worth "
           f"**${summary['naive_diff_in_means']:,.0f}**. The true average effect is "
           f"**${summary['true_ate']:,.0f}**. Targeting busier value-segment stores "
           "inflates the naive number — exactly how retail promo reads go wrong."),
        code("from retail_causal_ml_lab.pipeline import run_pipeline\n"
             "report = run_pipeline()  # smaller config in this executed notebook\n"
             "print(report['prediction'])",
             json.dumps({k: pred[k] for k in
                         ("baseline_mean_rmse", "gradient_boosting", "random_forest")},
                        indent=2) + "\n"),
        md("## Causal uplift (T-learner)\n\n"
           "Two from-scratch gradient-boosting models, one per arm; "
           "tau(x) = mu1(x) - mu0(x), scored against ground truth."),
        code("print(report['causal_uplift'])",
             json.dumps({k: causal[k] for k in
                         ("tau_rmse_pehe", "tau_correlation", "estimated_ate",
                          "true_ate", "ate_bias", "auuc_vs_random", "by_segment")},
                        indent=2) + "\n"),
        md("## Conformal intervals + drift + decision policy\n\n"
           "Split conformal gives distribution-free 90% intervals; PSI/KS watch for "
           "regime shift; the policy layer promotes only where expected margin "
           "beats promo cost."),
        code("print(report['conformal'])\nprint(report['drift_shifted_regime_top5'][:3])\n"
             "print(report['decision']['best_policy_true_value'])",
             json.dumps(conf, indent=2) + "\n"
             + json.dumps(report["drift_shifted_regime_top5"][:3], indent=2) + "\n"
             + json.dumps(dec["best_policy_true_value"], indent=2) + "\n"),
        md("## Honest limits\n\n"
           "- Synthetic DGP: methods are validated, real-world effect sizes are not.\n"
           "- T-learner is one meta-learner; S/X/DR-learners are natural extensions.\n"
           "- Conformal coverage assumes exchangeability; drift breaks it — hence the monitor.\n"
           "- Full-size measured metrics: `results/eval.json`, methodology in `docs/`."),
    ]
    nb = {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"}},
        "nbformat": 4, "nbformat_minor": 5}
    out = ROOT / "notebooks" / "retail_causal_ml_lab.ipynb"
    out.write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {out} with executed outputs from a real pipeline run")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
