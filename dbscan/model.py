"""DBSCAN: clusters are dense regions separated by sparse ones.

A core point has at least min_samples points (itself included) within eps.
Clusters grow outwards from core points through their neighbours. Points that
no core point reaches are noise, labelled -1. The number of clusters is found
automatically and clusters can have any shape.
"""

import numpy as np

from distances import squared_distances


class DBSCAN:
    def __init__(self, eps=0.5, min_samples=5):
        self.eps = eps
        self.min_samples = min_samples

    def fit_predict(self, X):
        is_neighbour = squared_distances(X, X) <= self.eps**2
        is_core = is_neighbour.sum(axis=1) >= self.min_samples
        labels = np.full(len(X), -1)
        cluster = 0

        for start in np.flatnonzero(is_core):
            if labels[start] != -1:
                continue
            labels[start] = cluster
            to_visit = [start]
            while to_visit:
                point = to_visit.pop()
                if not is_core[point]:  # border points do not spread the cluster
                    continue
                new = np.flatnonzero(is_neighbour[point] & (labels == -1))
                labels[new] = cluster
                to_visit.extend(new)
            cluster += 1
        return labels
