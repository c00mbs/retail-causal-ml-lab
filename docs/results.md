# Results — measured, labeled, reproducible

Source of truth: `results/eval.json`, produced by `scripts/run_eval.py`.
Configuration: 60 stores × 52 weeks (3,120 rows), seed 20261222,
gradient boosting 180 trees / lr 0.06 / depth 3 / min-leaf 20,
split 1,872 train / 624 calibration / 624 test.
Report SHA-256: `33e3b56424d47f2e69e9c878304bc2aea14880b387bce43922b984d4abdc0c6e`
(identical across three consecutive runs; runtime excluded from the hash).

**Data label: SYNTHETIC panel with known ground truth — not real store data.**

## Data summary

| Quantity | Value |
|---|---:|
| Mean weekly sales | $17,337.46 |
| Treated share | 38.65% |
| Mean sales, treated | $20,080.21 |
| Mean sales, control | $15,609.26 |
| Naive difference-in-means | $4,470.95 |
| True ATE | $1,776.37 |
| True ATT | $2,345.08 |

The naive gap overstates the true effect by ~2.5× because promotion
assignment is targeted (propensity rises with foot traffic, prior sales,
and value segment). ATT > ATE confirms targeting reaches higher-effect
store-weeks — good targeting, bad naive evaluation.

## Prediction (test split)

| Model | RMSE | MAE | R² |
|---|---:|---:|---:|
| Mean baseline | $4,300.29 | — | — |
| Gradient boosting (from scratch) | $1,610.47 | $1,289.97 | 0.8597 |
| Random forest (from scratch) | $1,689.45 | $1,336.18 | 0.8457 |

Training RMSE falls from $4,079.27 (first tree) to $1,336.36 (final);
test RMSE above train RMSE is the expected generalization gap, not hidden.
Feature importances: prior_sales_k 0.2375, foot_traffic_k 0.1636,
avg_price 0.1263, assortment_100s 0.0926, local_income_k 0.0769,
season_cos 0.0720, traffic_x_price 0.0659, season_sin 0.0574,
traffic_x_weekend 0.0507, competitor_promo 0.0335, competitor_x_value
0.0216, remainder ≤0.0013. Segment one-hots carry ~0 importance because
segment information already flows through traffic/price/income — an honest
artifact of correlated features, noted rather than dressed up.

## Causal uplift (T-learner, test split)

| Metric | Value |
|---|---:|
| tau RMSE (PEHE-style, vs ground truth) | $698.43 |
| tau correlation | 0.863 |
| Estimated ATE | $1,823.22 |
| True ATE (test) | $1,790.66 |
| ATE bias | +$32.57 (~1.8%) |
| AUUC vs random (outcome-only) | +14.05 |
| Qini total gain per row | $4,328.78 |

Per segment (n, true mean tau → estimated): mainstream (236)
$1,754.41 → $1,819.80; premium (174) $140.19 → $237.92;
value (214) $3,172.59 → $3,115.97. The premium segment is overestimated
in relative terms (small true effects, floor at $60, fewer treated rows) —
the weakest cell in the table, and exactly where a DR-learner or
segment-conditional calibration would be tried next.

## Conformal prediction (α = 0.10)

Nominal coverage 90%, empirical **89.26%** (624 test rows), calibration
quantile q = $1,673.56, mean interval width $3,347.13. Coverage is
marginal; per-segment coverage is not claimed.

## Drift (PSI / KS, train vs test)

Same regime: top PSI 0.0255 (prior_sales_k), all features "stable" —
the monitor does not cry wolf on ordinary sampling variation.
Simulated shift (traffic ×1.35, price +$2): traffic_x_price PSI 1.9717
(KS 0.5652), foot_traffic_k 1.0904 (0.4428), avg_price 0.8963 (0.1741),
price_sq 0.8963 (0.1741) — alarm level, as designed.

## Decision policy (margin 0.32, promo cost $380, break-even tau $1,187.50)

| Policy | Promoted | True net value (test) |
|---|---:|---:|
| Promote none | 0% | $0.00 |
| Promote all | 100% | $120,438.24 |
| **Optimized threshold τ̂ ≥ $1,128.90** | **69.2%** | **$170,167.01** |

Optimized targeting beats promote-all by $49,728.77 (+41.3%) in true
value. Scored on estimated tau the same policy shows $186,559.71 — an
optimism gap of $16,392.70 that is reported, not hidden. On real data
this policy would need off-policy evaluation; here true-tau scoring is
the lab instrument.

## What this does and does not prove

Proves: the from-scratch ML, causal, conformal, drift, and decision code
recovers known truth under targeted assignment, with calibrated
uncertainty and a profitable targeting rule, reproducibly.
Does not prove: anything about real stores, real promotions, or real
effect sizes. See `methodology.md` for identification assumptions and limits.
