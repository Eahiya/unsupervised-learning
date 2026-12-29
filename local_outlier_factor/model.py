"""Local outlier factor (LOF): compare each point's density with its neighbours'.

A point in a much sparser spot than its nearest neighbours is an outlier.
Because the comparison is local, LOF works even when some clusters are
naturally denser than others. A score near 1 is normal; well above 1 is not.
"""

import numpy as np

from distances import squared_distances


class LocalOutlierFactor:
    def __init__(self, k=20, contamination=0.1):
        self.k = k
        self.contamination = contamination  # expected share of outliers

    def anomaly_score(self, X):
        """Score every row of X against the others; higher is more unusual."""
        if self.k >= len(X):
            raise ValueError("k must be less than the number of samples")
        D = np.sqrt(squared_distances(X, X))
        np.fill_diagonal(D, np.inf)  # a point is not its own neighbour
        neighbours = np.argsort(D, axis=1, kind="stable")[:, : self.k]
        distances = np.take_along_axis(D, neighbours, axis=1)

        # Reachability distance: never less than the neighbour's own k-distance,
        # which smooths out random variation inside dense areas.
        k_distance = distances[:, -1]
        reachability = np.maximum(distances, k_distance[neighbours])
        density = 1 / (reachability.mean(axis=1) + 1e-10)
        return density[neighbours].mean(axis=1) / density

    def fit_predict(self, X):
        """-1 for outliers and 1 for normal points."""
        score = self.anomaly_score(X)
        return np.where(score > np.quantile(score, 1 - self.contamination), -1, 1)
