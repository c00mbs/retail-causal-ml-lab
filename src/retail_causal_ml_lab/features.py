"""Feature engineering: scaling, interactions, and leakage discipline.

Only pre-treatment covariates enter the model. ``prior_sales`` is lagged by
construction in the generator; contemporaneous outcome-derived columns are
never used. The scaler is fit on train only and applied unchanged elsewhere
(the classic MLOps leakage trap, enforced by API shape).
"""
from __future__ import annotations

import math

from .data import FEATURE_NAMES, Row


class StandardScaler:
    def __init__(self) -> None:
        self.means: list[float] = []
        self.sds: list[float] = []

    def fit(self, X: list[list[float]]) -> "StandardScaler":
        if not X:
            raise ValueError("cannot fit scaler on empty data")
        d = len(X[0])
        self.means = [sum(r[j] for r in X) / len(X) for j in range(d)]
        self.sds = []
        for j in range(d):
            var = sum((r[j] - self.means[j]) ** 2 for r in X) / len(X)
            self.sds.append(math.sqrt(var) or 1.0)
        return self

    def transform(self, X: list[list[float]]) -> list[list[float]]:
        if not self.means:
            raise RuntimeError("scaler is not fitted")
        return [[(v - self.means[j]) / self.sds[j] for j, v in enumerate(r)] for r in X]

    def fit_transform(self, X: list[list[float]]) -> list[list[float]]:
        return self.fit(X).transform(X)


def add_interactions(X: list[list[float]]) -> list[list[float]]:
    """Domain interactions a retail operator would name: traffic x price,
    traffic x weekend, competitor x value-segment, price squared."""
    out = []
    for r in X:
        traffic, price = r[0], r[1]
        competitor, weekend, seg_value = r[4], r[5], r[9]
        out.append(r + [traffic * price / 100.0, traffic * weekend,
                        competitor * seg_value, price * price / 100.0])
    return out


INTERACTION_NAMES = ["traffic_x_price", "traffic_x_weekend",
                     "competitor_x_value", "price_sq"]
ALL_FEATURE_NAMES = FEATURE_NAMES + INTERACTION_NAMES


def design_matrix(rows: list[Row]) -> list[list[float]]:
    return add_interactions([r.features() for r in rows])


def feature_summary(rows: list[Row]) -> list[dict]:
    X = design_matrix(rows)
    out = []
    for j, name in enumerate(ALL_FEATURE_NAMES):
        col = [r[j] for r in X]
        m = sum(col) / len(col)
        sd = math.sqrt(sum((v - m) ** 2 for v in col) / len(col))
        out.append({"feature": name, "mean": round(m, 4), "sd": round(sd, 4),
                    "min": round(min(col), 4), "max": round(max(col), 4)})
    return out
