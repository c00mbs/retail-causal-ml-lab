"""Causal uplift: T-learner meta-learner + honest uplift evaluation.

Prediction asks "what will sales be?"; causal inference asks "what will the
promotion *cause*?" Because promotions here are targeted (confounded), the
naive treated-minus-control difference is biased. The T-learner fits one
outcome model per arm, mu1(x) and mu0(x), and estimates tau(x)=mu1-mu0.
With synthetic ground truth we can score tau directly (PEHE-style RMSE and
correlation) — impossible on real data, where Qini/AUUC curves are the
standard proxy. Both are reported; neither is hidden.
"""
from __future__ import annotations

from .data import Row
from .features import design_matrix
from .models import GradientBoostingRegressor, pearson, rmse


class TLearner:
    def __init__(self, **gbm_kwargs):
        self.kwargs = gbm_kwargs or dict(n_estimators=180, learning_rate=0.06,
                                         max_depth=3, min_samples_leaf=20)
        self.mu1: GradientBoostingRegressor | None = None
        self.mu0: GradientBoostingRegressor | None = None

    def fit(self, rows: list[Row]) -> "TLearner":
        treated = [r for r in rows if r.treatment]
        control = [r for r in rows if not r.treatment]
        if len(treated) < 50 or len(control) < 50:
            raise ValueError("T-learner needs >=50 rows per arm")
        self.mu1 = GradientBoostingRegressor(**self.kwargs).fit(
            design_matrix(treated), [r.sales for r in treated])
        self.mu0 = GradientBoostingRegressor(**self.kwargs).fit(
            design_matrix(control), [r.sales for r in control])
        return self

    def predict_tau(self, rows: list[Row]) -> list[float]:
        if self.mu1 is None or self.mu0 is None:
            raise RuntimeError("T-learner is not fitted")
        X = design_matrix(rows)
        return [a - b for a, b in zip(self.mu1.predict(X), self.mu0.predict(X))]

    def predict_outcome(self, rows: list[Row]) -> list[float]:
        """Factual-arm prediction (for conformal calibration)."""
        if self.mu1 is None or self.mu0 is None:
            raise RuntimeError("T-learner is not fitted")
        X = design_matrix(rows)
        p1, p0 = self.mu1.predict(X), self.mu0.predict(X)
        return [p1[i] if rows[i].treatment else p0[i] for i in range(len(rows))]


def uplift_metrics(rows: list[Row], tau_hat: list[float]) -> dict:
    tau = [r.tau_true for r in rows]
    return {
        "tau_rmse_pehe": round(rmse(tau, tau_hat), 2),
        "tau_correlation": round(pearson(tau, tau_hat), 4),
        "estimated_ate": round(sum(tau_hat) / len(tau_hat), 2),
        "true_ate": round(sum(tau) / len(tau), 2),
        "ate_bias": round(sum(tau_hat) / len(tau_hat) - sum(tau) / len(tau), 2),
    }


def qini_auuc(rows: list[Row], tau_hat: list[float]) -> dict:
    """AUUC/Qini from observed outcomes only (no ground truth used):
    rank by predicted uplift, accumulate incremental gain vs random targeting."""
    order = sorted(range(len(rows)), key=lambda i: -tau_hat[i])
    n_t = sum(r.treatment for r in rows)
    n_c = len(rows) - n_t
    if n_t == 0 or n_c == 0:
        raise ValueError("need both arms for Qini")
    cum_t = cum_c = 0
    sum_t = sum_c = 0.0
    area = 0.0
    prev_x = prev_y = 0.0
    total_gain = None
    points = []
    for k, i in enumerate(order, start=1):
        r = rows[i]
        if r.treatment:
            cum_t += 1
            sum_t += r.sales
        else:
            cum_c += 1
            sum_c += r.sales
        if cum_t and cum_c:
            gain = (sum_t / cum_t - sum_c / cum_c) * (cum_t + cum_c) / len(rows)
        else:
            gain = 0.0
        points.append((k / len(rows), gain))
    total_gain = points[-1][1]
    for x, y in points:
        # area between uplift curve and random-targeting diagonal
        area += (x - prev_x) * ((y - total_gain * x) + (prev_y - total_gain * prev_x)) / 2
        prev_x, prev_y = x, y
    return {"auuc_vs_random": round(area, 2),
            "qini_total_gain_per_row": round(total_gain, 2)}


def segment_uplift(rows: list[Row], tau_hat: list[float]) -> list[dict]:
    out = []
    for seg in sorted({r.segment for r in rows}):
        idx = [i for i, r in enumerate(rows) if r.segment == seg]
        out.append({
            "segment": seg, "n": len(idx),
            "true_tau_mean": round(sum(rows[i].tau_true for i in idx) / len(idx), 2),
            "estimated_tau_mean": round(sum(tau_hat[i] for i in idx) / len(idx), 2),
        })
    return out
