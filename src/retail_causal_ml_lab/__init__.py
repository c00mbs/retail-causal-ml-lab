"""Retail Causal ML Lab.

A stdlib-only Data Science + Machine Learning + MLOps laboratory:
synthetic-but-labeled retail panel data with known ground truth,
from-scratch gradient boosting, causal uplift (T-learner), split
conformal prediction intervals, drift monitoring (PSI / KS), and
decision-cost optimization, wrapped in a reproducible eval harness.
"""

from .uplift_triples import (UpliftTriple, evaluate_triples,
                             make_triples, oracle_check)

__version__ = "1.0.0"
__all__ = ["__version__", "UpliftTriple", "evaluate_triples",
           "make_triples", "oracle_check"]
