"""Split conformal prediction: distribution-free intervals with a
finite-sample coverage guarantee under exchangeability. A point forecast
without an interval is not a decision-grade forecast; conformal gives the
honest width, calibrated on held-out data the model never trained on.
"""
from __future__ import annotations

import math


class SplitConformal:
    def __init__(self, alpha: float = 0.10):
        if not 0 < alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        self.alpha = alpha
        self.q: float | None = None

    def calibrate(self, y_true: list[float], y_pred: list[float]) -> float:
        if not y_true or len(y_true) != len(y_pred):
            raise ValueError("calibration arrays must be non-empty and aligned")
        scores = sorted(abs(a - b) for a, b in zip(y_true, y_pred))
        # finite-sample corrected quantile level
        level = math.ceil((len(scores) + 1) * (1 - self.alpha)) / len(scores)
        idx = min(len(scores) - 1, max(0, math.ceil(level * len(scores)) - 1))
        self.q = scores[idx]
        return self.q

    def intervals(self, y_pred: list[float]) -> list[tuple[float, float]]:
        if self.q is None:
            raise RuntimeError("conformal calibrator is not calibrated")
        return [(p - self.q, p + self.q) for p in y_pred]

    def evaluate(self, y_true: list[float], y_pred: list[float]) -> dict:
        iv = self.intervals(y_pred)
        covered = sum(1 for y, (lo, hi) in zip(y_true, iv) if lo <= y <= hi)
        return {
            "alpha": self.alpha,
            "nominal_coverage": round(1 - self.alpha, 3),
            "empirical_coverage": round(covered / len(y_true), 4),
            "mean_interval_width": round(2 * self.q, 2),
            "calibration_quantile_q": round(self.q, 2),
            "n_test": len(y_true),
        }
