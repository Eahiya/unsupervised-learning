"""K-means: split the data into k groups around their centres.

Repeat until nothing moves:
  1. Assign every point to its nearest centre.
  2. Move every centre to the mean of its points.
The result depends on the starting centres. k-means++ spreads them out, and
the whole procedure is repeated n_init times, keeping the tightest result.
"""

import numpy as np

from distances import squared_distances


class KMeans:
    def __init__(self, n_clusters=3, n_init=10, n_iters=300, seed=0):
        self.n_clusters = n_clusters
        self.n_init = n_init
        self.n_iters = n_iters
        self.seed = seed

    def _initial_centres(self, X, rng):
        """k-means++: far-away points are more likely to become centres."""
        centres = X[[rng.integers(len(X))]]
        while len(centres) < self.n_clusters:
            nearest = squared_distances(X, centres).min(axis=1)
            total = nearest.sum()
            p = nearest / total if total > 0 else None
            centres = np.vstack([centres, X[rng.choice(len(X), p=p)]])
        return centres

    def _run_once(self, X, rng):
        centres = self._initial_centres(X, rng)
        for _ in range(self.n_iters):
            distances = squared_distances(X, centres)
            labels = distances.argmin(axis=1)
            new_centres = centres.copy()
            for k in range(self.n_clusters):
                if np.any(labels == k):
                    new_centres[k] = X[labels == k].mean(axis=0)
                else:  # restart an empty cluster at the worst-fitted point
                    new_centres[k] = X[distances.min(axis=1).argmax()]
            if np.allclose(new_centres, centres):
                break
            centres = new_centres
        inertia = squared_distances(X, centres).min(axis=1).sum()
        return inertia, centres

    def fit(self, X):
        rng = np.random.default_rng(self.seed)
        runs = [self._run_once(X, rng) for _ in range(self.n_init)]
        # Inertia is the total squared distance from points to their centre.
        self.inertia, self.centres = min(runs, key=lambda run: run[0])
        return self

    def predict(self, X):
        return squared_distances(X, self.centres).argmin(axis=1)

    def fit_predict(self, X):
        return self.fit(X).predict(X)
