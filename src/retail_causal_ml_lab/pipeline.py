"""End-to-end reproducible pipeline: Data Science -> ML -> causal -> MLOps.

One function, one seed, one JSON-serializable report. Every number in the
README and docs/results.md comes from this report — measured, never typed
from memory. Run it three times; the metrics must be identical.
"""
from __future__ import annotations

import hashlib
import json
import time

from . import __version__
from .causal import TLearner, qini_auuc, segment_uplift, uplift_metrics
from .config import LabConfig
from .conformal import SplitConformal
from .data import PanelConfig, generate_panel, split_rows, summarize
from .decision import optimize_policy
from .drift import drift_report, shifted_copy
from .features import ALL_FEATURE_NAMES, design_matrix, feature_summary
from .models import GradientBoostingRegressor, RandomForestRegressor, mae, r2, rmse


def run_pipeline(cfg: LabConfig | None = None) -> dict:
    cfg = (cfg or LabConfig()).validate()
    t0 = time.perf_counter()
    rows = generate_panel(PanelConfig(cfg.n_stores, cfg.n_weeks, cfg.seed, cfg.noise_sd))
    train, calib, test = split_rows(rows)
    X_train, y_train = design_matrix(train), [r.sales for r in train]
    X_test, y_test = design_matrix(test), [r.sales for r in test]
    baseline = [sum(y_train) / len(y_train)] * len(y_test)

    gbm = GradientBoostingRegressor(
        n_estimators=cfg.n_estimators, learning_rate=cfg.learning_rate,
        max_depth=cfg.max_depth, min_samples_leaf=cfg.min_samples_leaf)
    gbm.fit(X_train, y_train)
    gbm_pred = gbm.predict(X_test)

    forest = RandomForestRegressor(n_estimators=40, max_depth=8, min_samples_leaf=5)
    forest.fit(X_train, y_train)
    forest_pred = forest.predict(X_test)

    learner = TLearner(n_estimators=cfg.n_estimators,
                       learning_rate=cfg.learning_rate, max_depth=cfg.max_depth,
                       min_samples_leaf=cfg.min_samples_leaf)
    learner.fit(train)
    tau_hat = learner.predict_tau(test)

    conformal = SplitConformal(alpha=cfg.conformal_alpha)
    conformal.calibrate([r.sales for r in calib], learner.predict_outcome(calib))
    conformal_eval = conformal.evaluate(y_test, learner.predict_outcome(test))

    drift_stable = drift_report(train, test)
    drift_shifted = drift_report(train, shifted_copy(test))

    report = {
        "lab": "retail-causal-ml-lab",
        "version": __version__,
        "data_label": "SYNTHETIC panel with known ground truth — not real store data",
        "config": cfg.to_dict(),
        "data_summary": summarize(rows),
        "split_sizes": {"train": len(train), "calibration": len(calib), "test": len(test)},
        "feature_summary": feature_summary(rows),
        "prediction": {
            "baseline_mean_rmse": round(rmse(y_test, baseline), 2),
            "gradient_boosting": {
                "rmse": round(rmse(y_test, gbm_pred), 2),
                "mae": round(mae(y_test, gbm_pred), 2),
                "r2": round(r2(y_test, gbm_pred), 4),
                "train_rmse_first_tree": round(gbm.train_loss_[0], 2),
                "train_rmse_final": round(gbm.train_loss_[-1], 2),
            },
            "random_forest": {
                "rmse": round(rmse(y_test, forest_pred), 2),
                "mae": round(mae(y_test, forest_pred), 2),
                "r2": round(r2(y_test, forest_pred), 4),
            },
            "feature_importances": [
                {"feature": n, "importance": round(v, 4)}
                for n, v in sorted(zip(ALL_FEATURE_NAMES, gbm.feature_importances()),
                                   key=lambda t: -t[1])],
        },
        "causal_uplift": {
            **uplift_metrics(test, tau_hat),
            **qini_auuc(test, tau_hat),
            "naive_diff_in_means_all_data": summarize(rows)["naive_diff_in_means"],
            "by_segment": segment_uplift(test, tau_hat),
        },
        "conformal": conformal_eval,
        "drift_same_regime_top5": drift_stable[:5],
        "drift_shifted_regime_top5": drift_shifted[:5],
        "decision": optimize_policy(test, tau_hat, cfg.gross_margin, cfg.promo_cost),
        "runtime_seconds": round(time.perf_counter() - t0, 3),
    }
    # Content hash over everything except runtime: reproducibility fingerprint.
    stable = {k: v for k, v in report.items() if k != "runtime_seconds"}
    report["report_sha256"] = hashlib.sha256(
        json.dumps(stable, sort_keys=True).encode()).hexdigest()
    return report


def main() -> int:
    print(json.dumps(run_pipeline(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
