"""Mean shift: every point climbs to the nearest peak of the data's density.

Each point is moved repeatedly to the mean of all data within the bandwidth.
Points that end up at the same peak form one cluster, so the number of
clusters is found automatically. A larger bandwidth gives fewer clusters.
"""

import numpy as np

from distances import squared_distances


class MeanShift:
    def __init__(self, bandwidth=1.0, n_iters=300, tol=1e-3):
        self.bandwidth = bandwidth
        self.n_iters = n_iters
        self.tol = tol

    def _window(self, points, X):
        """1 where a data point lies within the bandwidth, otherwise 0."""
        return (squared_distances(points, X) <= self.bandwidth**2).astype(float)

    def fit(self, X):
        points = X.astype(float)
        for _ in range(self.n_iters):
            window = self._window(points, X)
            shifted = window @ X / window.sum(axis=1, keepdims=True)
            movement = np.linalg.norm(shifted - points, axis=1).max()
            points = shifted
            if movement < self.tol * self.bandwidth:
                break

        # Keep the densest peak of every group closer than the bandwidth.
        density = self._window(points, X).sum(axis=1)
        peaks = []
        for i in np.argsort(-density, kind="stable"):
            if all(np.linalg.norm(points[i] - p) > self.bandwidth for p in peaks):
                peaks.append(points[i])
        self.centres = np.array(peaks)
        return self

    def predict(self, X):
        return squared_distances(X, self.centres).argmin(axis=1)

    def fit_predict(self, X):
        return self.fit(X).predict(X)
