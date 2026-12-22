"""Decision-cost optimization: turn uplift estimates into a promotion policy.

A promotion is worth running where expected incremental margin exceeds its
cost:  value(x) = tau_hat(x) * gross_margin - promo_cost.
We sweep the targeting threshold and report net value against two honest
baselines — promote everyone, promote no one — evaluated on *true* tau in
this synthetic lab (and, separately, on estimated tau, so the optimism gap
of deciding on your own estimates is visible, not hidden).
"""
from __future__ import annotations

from .data import Row


def policy_value(rows: list[Row], tau_hat: list[float], threshold: float,
                 gross_margin: float = 0.32, promo_cost: float = 380.0,
                 use_true_tau: bool = True) -> dict:
    if not 0 < gross_margin <= 1 or promo_cost < 0:
        raise ValueError("gross_margin in (0,1], promo_cost >= 0")
    chosen = [i for i, t in enumerate(tau_hat) if t >= threshold]
    tau = [r.tau_true if use_true_tau else tau_hat[i] for i, r in enumerate(rows)]
    net = sum(tau[i] * gross_margin - promo_cost for i in chosen)
    return {"threshold": round(threshold, 2), "n_promoted": len(chosen),
            "share_promoted": round(len(chosen) / len(rows), 4),
            "net_value_total": round(net, 2),
            "net_value_per_row": round(net / len(rows), 2)}


def optimize_policy(rows: list[Row], tau_hat: list[float],
                    gross_margin: float = 0.32, promo_cost: float = 380.0) -> dict:
    breakeven = promo_cost / gross_margin
    candidates = sorted({round(t, 2) for t in tau_hat[:: max(1, len(tau_hat) // 200)]})
    sweep = [policy_value(rows, tau_hat, t, gross_margin, promo_cost)
             for t in candidates]
    best = max(sweep, key=lambda s: s["net_value_total"])
    promote_all = policy_value(rows, tau_hat, float("-inf"), gross_margin, promo_cost)
    promote_all["threshold"] = None
    estimated_view = policy_value(rows, tau_hat, best["threshold"],
                                  gross_margin, promo_cost, use_true_tau=False)
    return {
        "gross_margin": gross_margin, "promo_cost": promo_cost,
        "breakeven_tau": round(breakeven, 2),
        "best_policy_true_value": best,
        "best_policy_estimated_value": estimated_view,
        "optimism_gap": round(estimated_view["net_value_total"]
                              - best["net_value_total"], 2),
        "promote_all_true_value": promote_all,
        "promote_none_true_value": 0.0,
        "uplift_vs_promote_all": round(
            best["net_value_total"] - promote_all["net_value_total"], 2),
        "sweep_top5": sorted(sweep, key=lambda s: -s["net_value_total"])[:5],
    }
