"""Isolation forest: anomalies are easy to separate from everything else.

Each tree splits a small sample at random features and random thresholds.
Unusual points end up alone after only a few splits, so a short average path
across many trees means a likely anomaly.
"""

import numpy as np


def _average_path(n):
    """Expected path length in a random tree built on n points."""
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    return 2 * (np.log(n - 1) + np.euler_gamma) - 2 * (n - 1) / n


class IsolationForest:
    def __init__(self, n_trees=100, sample_size=256, contamination=0.1, seed=0):
        self.n_trees = n_trees
        self.sample_size = sample_size
        self.contamination = contamination  # expected share of anomalies
        self.seed = seed

    def _grow(self, X, depth, max_depth, rng):
        splittable = np.flatnonzero(X.min(axis=0) < X.max(axis=0))
        if depth >= max_depth or len(splittable) == 0:
            # A crowded leaf counts as the path a deeper tree would have had.
            return {"length": depth + _average_path(len(X))}
        feature = rng.choice(splittable)
        threshold = rng.uniform(X[:, feature].min(), X[:, feature].max())
        left = X[:, feature] <= threshold
        return {
            "feature": feature,
            "threshold": threshold,
            "left": self._grow(X[left], depth + 1, max_depth, rng),
            "right": self._grow(X[~left], depth + 1, max_depth, rng),
        }

    def _path_lengths(self, node, X):
        if "length" in node:
            return np.full(len(X), node["length"])
        left = X[:, node["feature"]] <= node["threshold"]
        lengths = np.empty(len(X))
        lengths[left] = self._path_lengths(node["left"], X[left])
        lengths[~left] = self._path_lengths(node["right"], X[~left])
        return lengths

    def fit(self, X):
        if len(X) < 2:
            raise ValueError("at least two samples are needed")
        rng = np.random.default_rng(self.seed)
        size = min(self.sample_size, len(X))
        max_depth = int(np.ceil(np.log2(size)))
        self.normaliser = _average_path(size)
        self.trees = []
        for _ in range(self.n_trees):
            rows = rng.choice(len(X), size, replace=False)
            self.trees.append(self._grow(X[rows], 0, max_depth, rng))
        self.threshold = np.quantile(self.anomaly_score(X), 1 - self.contamination)
        return self

    def anomaly_score(self, X):
        """Between 0 and 1; higher means more unusual."""
        lengths = np.mean([self._path_lengths(t, X) for t in self.trees], axis=0)
        return 2 ** (-lengths / self.normaliser)

    def predict(self, X):
        """-1 for anomalies and 1 for normal points."""
        return np.where(self.anomaly_score(X) > self.threshold, -1, 1)
