"""Synthetic-but-labeled retail panel generator with known ground truth.

Every row is generated, never observed. The data-generating process (DGP)
is written down here so that evaluation can compare estimates against the
*true* heterogeneous treatment effect tau(x), which is unknowable with real
observational data. That is the point of the lab: method validation under
known truth, before any claim about a real store.

DGP sketch (per store-week):
  baseline demand  = store effect + seasonality + trend + price elasticity
                     + assortment + foot-traffic signal + noise
  propensity       = logistic(foot traffic, prior sales, segment)  [confounding:
                     promotions are *targeted*, not randomized]
  treatment        = Bernoulli(propensity)   (a price promotion / display)
  tau(x)           = heterogeneous lift: larger for value segment, high
                     foot traffic, low baseline price sensitivity, weekends
  outcome (sales $)= baseline + treatment * tau(x) + noise
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

SEGMENTS = ("value", "mainstream", "premium")


@dataclass(frozen=True)
class PanelConfig:
    n_stores: int = 60
    n_weeks: int = 52
    seed: int = 20261222
    noise_sd: float = 420.0

    def validate(self) -> None:
        if not 5 <= self.n_stores <= 5000:
            raise ValueError("n_stores must be in [5, 5000]")
        if not 8 <= self.n_weeks <= 520:
            raise ValueError("n_weeks must be in [8, 520]")
        if self.noise_sd < 0:
            raise ValueError("noise_sd must be >= 0")


@dataclass
class Row:
    store_id: int
    week: int
    segment: str
    foot_traffic: float        # thousands of visitors
    avg_price: float           # dollars
    assortment: float          # active SKUs (hundreds)
    local_income_k: float      # catchment median income, $k
    competitor_promo: int      # 0/1 rival promotion that week
    is_weekend_heavy: int      # 0/1 week contains a holiday weekend
    prior_sales: float         # lagged sales (feature, filled after gen)
    propensity: float          # true P(treatment=1 | x)
    treatment: int             # promotion applied
    tau_true: float            # ground-truth individual treatment effect ($)
    sales: float               # observed outcome ($)

    def features(self) -> list[float]:
        seg = [1.0 if self.segment == s else 0.0 for s in SEGMENTS]
        return [
            self.foot_traffic, self.avg_price, self.assortment,
            self.local_income_k, float(self.competitor_promo),
            float(self.is_weekend_heavy), self.prior_sales / 1000.0,
            math.sin(2 * math.pi * self.week / 52.0),
            math.cos(2 * math.pi * self.week / 52.0),
        ] + seg


FEATURE_NAMES = [
    "foot_traffic_k", "avg_price", "assortment_100s", "local_income_k",
    "competitor_promo", "weekend_heavy", "prior_sales_k",
    "season_sin", "season_cos",
    "seg_value", "seg_mainstream", "seg_premium",
]


def _logistic(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


def true_tau(segment: str, foot_traffic: float, avg_price: float,
             competitor_promo: int, weekend: int) -> float:
    """Ground-truth heterogeneous promotion lift, in dollars of weekly sales."""
    base = {"value": 2600.0, "mainstream": 1700.0, "premium": 750.0}[segment]
    tau = base
    tau += 140.0 * (foot_traffic - 8.0)          # busier stores convert more
    tau -= 55.0 * (avg_price - 18.0)             # high shelf price blunts promo
    tau -= 650.0 * competitor_promo              # rival promo cannibalizes
    tau += 520.0 * weekend                       # holiday weekends amplify
    return max(60.0, tau)


def generate_panel(cfg: PanelConfig | None = None) -> list[Row]:
    cfg = cfg or PanelConfig()
    cfg.validate()
    rng = random.Random(cfg.seed)
    rows: list[Row] = []
    for store in range(cfg.n_stores):
        segment = SEGMENTS[store % 3] if store < 3 else rng.choice(SEGMENTS)
        store_effect = rng.gauss(0, 1500)
        base_traffic = {"value": 11.0, "mainstream": 8.5, "premium": 5.5}[segment] + rng.gauss(0, 1.2)
        base_price = {"value": 12.0, "mainstream": 18.0, "premium": 29.0}[segment] + rng.gauss(0, 1.5)
        assortment = rng.uniform(18, 46)
        income = {"value": 46, "mainstream": 68, "premium": 104}[segment] + rng.gauss(0, 7)
        prior = 14000.0 + store_effect
        for week in range(cfg.n_weeks):
            season = 1800.0 * math.sin(2 * math.pi * (week - 6) / 52.0)
            trend = 22.0 * week
            traffic = max(1.5, base_traffic + 1.1 * math.sin(2 * math.pi * week / 52.0) + rng.gauss(0, 0.8))
            price = max(4.0, base_price + rng.gauss(0, 0.7))
            competitor = 1 if rng.random() < 0.22 else 0
            weekend = 1 if week % 13 in (0, 6) else 0
            baseline = (
                9500.0 + store_effect + season + trend
                + 780.0 * traffic - 210.0 * price + 65.0 * assortment
                + 28.0 * income - 900.0 * competitor + 700.0 * weekend
            )
            # Targeted promotion assignment => confounding by design.
            z = -0.9 + 0.16 * (traffic - 8) + 0.00004 * (prior - 14000) \
                + (0.55 if segment == "value" else -0.35 if segment == "premium" else 0.0)
            propensity = _logistic(z)
            treatment = 1 if rng.random() < propensity else 0
            tau = true_tau(segment, traffic, price, competitor, weekend)
            sales = baseline + treatment * tau + rng.gauss(0, cfg.noise_sd)
            rows.append(Row(
                store_id=store, week=week, segment=segment,
                foot_traffic=round(traffic, 4), avg_price=round(price, 4),
                assortment=round(assortment, 4), local_income_k=round(income, 4),
                competitor_promo=competitor, is_weekend_heavy=weekend,
                prior_sales=round(prior, 2), propensity=round(propensity, 6),
                treatment=treatment, tau_true=round(tau, 2), sales=round(sales, 2),
            ))
            prior = sales
    return rows


def split_rows(rows: list[Row], seed: int = 7,
               fractions: tuple[float, float, float] = (0.6, 0.2, 0.2)
               ) -> tuple[list[Row], list[Row], list[Row]]:
    """Deterministic shuffled train / calibration / test split."""
    if abs(sum(fractions) - 1.0) > 1e-9 or any(f <= 0 for f in fractions):
        raise ValueError("fractions must be positive and sum to 1")
    idx = list(range(len(rows)))
    random.Random(seed).shuffle(idx)
    n = len(rows)
    a, b = int(n * fractions[0]), int(n * (fractions[0] + fractions[1]))
    pick = lambda ids: [rows[i] for i in ids]  # noqa: E731
    return pick(idx[:a]), pick(idx[a:b]), pick(idx[b:])


def summarize(rows: list[Row]) -> dict:
    n = len(rows)
    treated = [r for r in rows if r.treatment]
    control = [r for r in rows if not r.treatment]
    mean = lambda xs: sum(xs) / len(xs) if xs else 0.0  # noqa: E731
    return {
        "n_rows": n,
        "n_stores": len({r.store_id for r in rows}),
        "n_weeks": len({r.week for r in rows}),
        "treated_share": round(len(treated) / n, 4),
        "mean_sales": round(mean([r.sales for r in rows]), 2),
        "mean_sales_treated": round(mean([r.sales for r in treated]), 2),
        "mean_sales_control": round(mean([r.sales for r in control]), 2),
        "naive_diff_in_means": round(
            mean([r.sales for r in treated]) - mean([r.sales for r in control]), 2),
        "true_ate": round(mean([r.tau_true for r in rows]), 2),
        "true_att": round(mean([r.tau_true for r in treated]), 2),
    }
