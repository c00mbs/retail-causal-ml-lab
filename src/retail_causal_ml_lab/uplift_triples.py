"""Relevance triples for uplift: pairwise ranking against known truth.

PEHE/RMSE (``causal.uplift_metrics``) grade tau magnitudes; Qini grades
the targeting curve from observed outcomes. Neither directly answers the
decision question: *given two store-weeks, does the model rank the one
with the larger true promotion lift first?* That is a relevance-triple
judgement -- (higher-tau row, lower-tau row, true gap) -- and because
this lab's data is synthetic with known ``tau_true``, triples can be
mined from ground truth and scored exactly.

Design choices, stated plainly:
* Pairs must clear ``min_gap`` dollars of true lift. Near-ties are label
  noise, not model error, and counting them punishes any ranker for
  coin flips. The gap distribution is reported, never hidden.
* Accuracy is reported both plain and gap-weighted: getting a $2,000-gap
  pair backwards costs more than a $50-gap pair, and the weighted number
  says so.
* Slices by segment pair (value-vs-premium etc.) show *where* ranking
  breaks, which a single scalar cannot.
* Sanity oracles included: scoring tau_true itself must give exactly 1.0
  and reversed tau exactly 0.0 -- if either fails, the harness is wrong,
  not the model.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from .data import Row


@dataclass(frozen=True)
class UpliftTriple:
    """``higher`` truly benefits more from promotion than ``lower``."""

    higher: int        # index into the rows list
    lower: int
    true_gap: float    # tau_true[higher] - tau_true[lower], dollars

    def __post_init__(self):
        if self.higher == self.lower:
            raise ValueError("triple rows must differ")
        if self.true_gap <= 0:
            raise ValueError("true_gap must be positive")


def make_triples(rows: list[Row], min_gap: float = 250.0,
                 max_triples: int = 2000, seed: int = 7) -> list[UpliftTriple]:
    """Mine deterministic ground-truth triples from labelled rows.

    Candidate pairs are sampled with a fixed seed (all pairs is O(n^2)
    and mostly redundant), kept only when the true gap clears
    ``min_gap``, and returned sorted so reruns are byte-identical.
    """
    if len(rows) < 2:
        raise ValueError("need at least two rows")
    if min_gap < 0 or max_triples <= 0:
        raise ValueError("min_gap >= 0 and max_triples > 0 required")
    rng = random.Random(seed)
    triples: list[UpliftTriple] = []
    seen: set[tuple[int, int]] = set()
    attempts = 0
    max_attempts = max_triples * 50
    while len(triples) < max_triples and attempts < max_attempts:
        attempts += 1
        i, j = rng.randrange(len(rows)), rng.randrange(len(rows))
        if i == j or (i, j) in seen or (j, i) in seen:
            continue
        seen.add((i, j))
        gap = rows[i].tau_true - rows[j].tau_true
        if abs(gap) < min_gap:
            continue
        higher, lower = (i, j) if gap > 0 else (j, i)
        triples.append(UpliftTriple(higher, lower, round(abs(gap), 2)))
    triples.sort(key=lambda t: (t.higher, t.lower))
    return triples


def evaluate_triples(rows: list[Row], tau_hat: list[float],
                     triples: list[UpliftTriple]) -> dict:
    """Score predicted tau on triples: plain + gap-weighted + slices."""
    if len(tau_hat) != len(rows):
        raise ValueError("tau_hat must align with rows")
    if not triples:
        raise ValueError("triples must be non-empty")
    wins = ties = losses = 0
    weighted_score = weighted_total = 0.0
    slices: dict[str, dict] = {}
    worst: list[dict] = []
    for triple in triples:
        margin = tau_hat[triple.higher] - tau_hat[triple.lower]
        credit = 1.0 if margin > 0 else 0.5 if margin == 0 else 0.0
        wins += margin > 0
        ties += margin == 0
        losses += margin < 0
        weighted_score += credit * triple.true_gap
        weighted_total += triple.true_gap
        key = (f"{rows[triple.higher].segment}"
               f">{rows[triple.lower].segment}")
        bucket = slices.setdefault(key, {"n": 0, "credit": 0.0})
        bucket["n"] += 1
        bucket["credit"] += credit
        if margin < 0:
            worst.append({"higher": triple.higher, "lower": triple.lower,
                          "true_gap": triple.true_gap,
                          "predicted_margin": round(margin, 2),
                          "higher_segment": rows[triple.higher].segment,
                          "lower_segment": rows[triple.lower].segment})
    worst.sort(key=lambda w: -w["true_gap"])
    n = len(triples)
    return {
        "n_triples": n, "wins": wins, "ties": ties, "losses": losses,
        "triple_accuracy": round((wins + 0.5 * ties) / n, 6),
        "gap_weighted_accuracy": round(weighted_score / weighted_total, 6)
        if weighted_total else 0.0,
        "mean_true_gap": round(weighted_total / n, 2),
        "segment_slices": {
            k: {"n": v["n"], "accuracy": round(v["credit"] / v["n"], 6)}
            for k, v in sorted(slices.items())},
        "worst_losses": worst[:10],
        "label": "SYNTHETIC ground truth (tau_true) — ranking validation, "
                 "not evidence about real stores",
    }


def oracle_check(rows: list[Row], triples: list[UpliftTriple]) -> dict:
    """Harness sanity: truth scores 1.0, reversed truth scores 0.0."""
    truth = [r.tau_true for r in rows]
    forward = evaluate_triples(rows, truth, triples)["triple_accuracy"]
    backward = evaluate_triples(
        rows, [-t for t in truth], triples)["triple_accuracy"]
    return {"truth_accuracy": forward, "reversed_accuracy": backward,
            "passed": forward == 1.0 and backward == 0.0}
