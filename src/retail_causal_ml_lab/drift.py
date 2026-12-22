"""MLOps drift monitoring: Population Stability Index (PSI) and the
two-sample Kolmogorov-Smirnov statistic, from scratch.

A model is a perishable good. PSI > 0.10 warrants a look, > 0.25 is the
conventional "significant shift" alarm; KS D is the max ECDF gap.
Thresholds are heuristics, stated as such — not laws of nature.
"""
from __future__ import annotations

import math

from .data import Row
from .features import ALL_FEATURE_NAMES, design_matrix


def _quantile(sorted_xs: list[float], q: float) -> float:
    if not sorted_xs:
        raise ValueError("empty sample")
    pos = q * (len(sorted_xs) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    if lo == hi:
        return sorted_xs[int(pos)]
    return sorted_xs[lo] * (hi - pos) + sorted_xs[hi] * (pos - lo)


def psi(reference: list[float], current: list[float], bins: int = 10) -> float:
    if not reference or not current or bins < 2:
        raise ValueError("need non-empty samples and bins >= 2")
    ref_sorted = sorted(reference)
    edges = sorted({_quantile(ref_sorted, i / bins) for i in range(1, bins)})
    def shares(xs: list[float]) -> list[float]:
        counts = [0] * (len(edges) + 1)
        for x in xs:
            k = 0
            while k < len(edges) and x > edges[k]:
                k += 1
            counts[k] += 1
        return [max(c / len(xs), 1e-4) for c in counts]
    ref_sh, cur_sh = shares(reference), shares(current)
    return sum((c - r) * math.log(c / r) for r, c in zip(ref_sh, cur_sh))


def ks_statistic(a: list[float], b: list[float]) -> float:
    if not a or not b:
        raise ValueError("KS needs two non-empty samples")
    sa, sb = sorted(a), sorted(b)
    i = j = 0
    d = 0.0
    for v in sorted(set(sa + sb)):
        while i < len(sa) and sa[i] <= v:
            i += 1
        while j < len(sb) and sb[j] <= v:
            j += 1
        d = max(d, abs(i / len(sa) - j / len(sb)))
    return d


def drift_report(reference_rows: list[Row], current_rows: list[Row]) -> list[dict]:
    X_ref, X_cur = design_matrix(reference_rows), design_matrix(current_rows)
    out = []
    for j, name in enumerate(ALL_FEATURE_NAMES):
        ref = [r[j] for r in X_ref]
        cur = [r[j] for r in X_cur]
        p, d = psi(ref, cur), ks_statistic(ref, cur)
        level = "alarm" if p > 0.25 else "watch" if p > 0.10 else "stable"
        out.append({"feature": name, "psi": round(p, 4), "ks_d": round(d, 4),
                    "level": level})
    return sorted(out, key=lambda r: -r["psi"])


def shifted_copy(rows: list[Row], traffic_multiplier: float = 1.35,
                 price_add: float = 2.0) -> list[Row]:
    """Simulate a regime shift (e.g. a competitor opens / inflation) to prove
    the monitor actually fires — a drift detector never tested on drift is
    decoration."""
    import copy
    out = []
    for r in rows:
        c = copy.copy(r)
        c.foot_traffic = round(r.foot_traffic * traffic_multiplier, 4)
        c.avg_price = round(r.avg_price + price_add, 4)
        out.append(c)
    return out
