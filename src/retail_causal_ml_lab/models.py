"""Machine learning from scratch: CART regression trees, gradient boosting,
and a bagged random forest. No numpy, no sklearn — every split, leaf value,
and shrinkage step is inspectable, which is how you learn (and audit) ML.

Gradient boosting here minimizes squared error: each tree fits the current
residuals (the negative gradient), predictions update by learning_rate * tree.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass


@dataclass
class _Node:
    value: float
    feature: int = -1
    threshold: float = 0.0
    left: "_Node | None" = None
    right: "_Node | None" = None

    @property
    def is_leaf(self) -> bool:
        return self.left is None


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def _sse(ys: list[float], m: float) -> float:
    return sum((y - m) ** 2 for y in ys)


class DecisionTreeRegressor:
    """CART with exhaustive best-split search over quantile thresholds."""

    def __init__(self, max_depth: int = 3, min_samples_leaf: int = 20,
                 max_thresholds: int = 24, feature_subset: int | None = None,
                 rng: random.Random | None = None):
        if max_depth < 1 or min_samples_leaf < 1:
            raise ValueError("max_depth and min_samples_leaf must be >= 1")
        self.max_depth, self.min_samples_leaf = max_depth, min_samples_leaf
        self.max_thresholds, self.feature_subset = max_thresholds, feature_subset
        self.rng = rng or random.Random(0)
        self.root: _Node | None = None
        self.importances_: list[float] = []

    def fit(self, X: list[list[float]], y: list[float]) -> "DecisionTreeRegressor":
        if not X or len(X) != len(y):
            raise ValueError("X and y must be non-empty and aligned")
        self.importances_ = [0.0] * len(X[0])
        self._cols = [list(col) for col in zip(*X)]  # column-major for fast sorts
        self.root = self._build(X, y, list(range(len(y))), depth=0)
        total = sum(self.importances_) or 1.0
        self.importances_ = [v / total for v in self.importances_]
        return self

    def _build(self, X, y, idx, depth) -> _Node:
        ys = [y[i] for i in idx]
        node = _Node(value=_mean(ys))
        if depth >= self.max_depth or len(idx) < 2 * self.min_samples_leaf:
            return node
        parent_sse = _sse(ys, node.value)
        if parent_sse <= 1e-12:
            return node
        d = len(X[0])
        feats = list(range(d))
        if self.feature_subset and self.feature_subset < d:
            feats = self.rng.sample(feats, self.feature_subset)
        best = None  # (gain, feature, threshold, left_idx, right_idx)
        total_sum, total_sq, n = sum(ys), sum(v * v for v in ys), len(ys)
        for j in feats:
            col = self._cols[j]
            order = sorted(idx, key=col.__getitem__)
            # Cumulative sums make each candidate split O(1): SSE = sumsq - sum^2/n.
            steps = max(1, n // self.max_thresholds)
            left_sum = left_sq = 0.0
            for k in range(1, n):
                v = y[order[k - 1]]
                left_sum += v
                left_sq += v * v
                if k < self.min_samples_leaf or k > n - self.min_samples_leaf:
                    continue
                if (k - self.min_samples_leaf) % steps:
                    continue
                if col[order[k - 1]] == col[order[k]]:
                    continue
                thr = (col[order[k - 1]] + col[order[k]]) / 2.0
                right_sum, right_sq = total_sum - left_sum, total_sq - left_sq
                sse = (left_sq - left_sum ** 2 / k) + \
                      (right_sq - right_sum ** 2 / (n - k))
                gain = parent_sse - sse
                if best is None or gain > best[0]:
                    best = (gain, j, thr, order[:k], order[k:])
        if best is None or best[0] <= 1e-9:
            return node
        gain, j, thr, left, right = best
        self.importances_[j] += gain
        node.feature, node.threshold = j, thr
        node.left = self._build(X, y, left, depth + 1)
        node.right = self._build(X, y, right, depth + 1)
        return node

    def predict_one(self, x: list[float]) -> float:
        if self.root is None:
            raise RuntimeError("tree is not fitted")
        node = self.root
        while not node.is_leaf:
            node = node.left if x[node.feature] <= node.threshold else node.right
        return node.value

    def predict(self, X: list[list[float]]) -> list[float]:
        return [self.predict_one(x) for x in X]


class GradientBoostingRegressor:
    """Squared-error gradient boosting of shallow CART trees."""

    def __init__(self, n_estimators: int = 220, learning_rate: float = 0.06,
                 max_depth: int = 3, min_samples_leaf: int = 20,
                 subsample: float = 0.85, seed: int = 11):
        if not 0 < learning_rate <= 1 or not 0 < subsample <= 1:
            raise ValueError("learning_rate and subsample must be in (0, 1]")
        self.n_estimators, self.learning_rate = n_estimators, learning_rate
        self.max_depth, self.min_samples_leaf = max_depth, min_samples_leaf
        self.subsample, self.seed = subsample, seed
        self.trees: list[DecisionTreeRegressor] = []
        self.init_: float = 0.0
        self.train_loss_: list[float] = []

    def fit(self, X: list[list[float]], y: list[float]) -> "GradientBoostingRegressor":
        rng = random.Random(self.seed)
        self.init_ = _mean(y)
        preds = [self.init_] * len(y)
        self.trees, self.train_loss_ = [], []
        for _ in range(self.n_estimators):
            residuals = [y[i] - preds[i] for i in range(len(y))]
            if self.subsample < 1.0:
                idx = rng.sample(range(len(y)), int(len(y) * self.subsample))
            else:
                idx = list(range(len(y)))
            tree = DecisionTreeRegressor(self.max_depth, self.min_samples_leaf)
            tree.fit([X[i] for i in idx], [residuals[i] for i in idx])
            self.trees.append(tree)
            for i in range(len(y)):
                preds[i] += self.learning_rate * tree.predict_one(X[i])
            self.train_loss_.append(
                math.sqrt(sum((y[i] - preds[i]) ** 2 for i in range(len(y))) / len(y)))
        return self

    def predict(self, X: list[list[float]]) -> list[float]:
        if not self.trees:
            raise RuntimeError("model is not fitted")
        out = [self.init_] * len(X)
        for tree in self.trees:
            for i, x in enumerate(X):
                out[i] += self.learning_rate * tree.predict_one(x)
        return out

    def feature_importances(self) -> list[float]:
        if not self.trees:
            raise RuntimeError("model is not fitted")
        d = len(self.trees[0].importances_)
        imp = [sum(t.importances_[j] for t in self.trees) / len(self.trees)
               for j in range(d)]
        total = sum(imp) or 1.0
        return [v / total for v in imp]


class RandomForestRegressor:
    """Bagged trees with per-split feature subsampling (variance reduction)."""

    def __init__(self, n_estimators: int = 60, max_depth: int = 8,
                 min_samples_leaf: int = 5, seed: int = 13):
        self.n_estimators, self.max_depth = n_estimators, max_depth
        self.min_samples_leaf, self.seed = min_samples_leaf, seed
        self.trees: list[DecisionTreeRegressor] = []

    def fit(self, X, y) -> "RandomForestRegressor":
        rng = random.Random(self.seed)
        d = len(X[0])
        subset = max(2, int(math.sqrt(d)) + 2)
        self.trees = []
        for _ in range(self.n_estimators):
            idx = [rng.randrange(len(y)) for _ in range(len(y))]  # bootstrap
            tree = DecisionTreeRegressor(
                self.max_depth, self.min_samples_leaf,
                feature_subset=subset, rng=random.Random(rng.randrange(1 << 30)))
            tree.fit([X[i] for i in idx], [y[i] for i in idx])
            self.trees.append(tree)
        return self

    def predict(self, X) -> list[float]:
        if not self.trees:
            raise RuntimeError("model is not fitted")
        cols = [t.predict(X) for t in self.trees]
        return [sum(c[i] for c in cols) / len(cols) for i in range(len(X))]


# ---- metrics ---------------------------------------------------------------
def rmse(y: list[float], p: list[float]) -> float:
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(y, p)) / len(y))


def mae(y: list[float], p: list[float]) -> float:
    return sum(abs(a - b) for a, b in zip(y, p)) / len(y)


def r2(y: list[float], p: list[float]) -> float:
    m = _mean(y)
    ss_tot = sum((a - m) ** 2 for a in y) or 1.0
    return 1.0 - sum((a - b) ** 2 for a, b in zip(y, p)) / ss_tot


def pearson(a: list[float], b: list[float]) -> float:
    ma, mb = _mean(a), _mean(b)
    num = sum((x - ma) * (z - mb) for x, z in zip(a, b))
    den = math.sqrt(sum((x - ma) ** 2 for x in a) * sum((z - mb) ** 2 for z in b))
    return num / den if den else 0.0
