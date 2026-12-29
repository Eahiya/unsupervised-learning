"""t-SNE: draw high-dimensional data in 2-D while keeping neighbours together.

Distances are turned into neighbour probabilities, both in the original space
(P) and on the 2-D map (Q). Gradient descent moves the map points until Q
matches P. Use the result for plots only: distances between clusters and
cluster sizes on the map carry little meaning.

This exact version compares all pairs, so keep to a few thousand points.
"""

import numpy as np

from distances import squared_distances
from pca.model import PCA


class TSNE:
    def __init__(self, n_components=2, perplexity=30, n_iters=1000):
        self.n_components = n_components
        self.perplexity = perplexity  # roughly the number of neighbours
        self.n_iters = n_iters

    def _neighbour_probabilities(self, X):
        n_samples = len(X)
        D = squared_distances(X, X)
        P = np.zeros((n_samples, n_samples))
        target = np.log(self.perplexity)
        for i in range(n_samples):
            d = np.delete(D[i], i)
            d -= d.min()  # does not change the result, but avoids underflow
            # Search for the precision that gives the requested perplexity.
            precision, low, high = 1.0, 0.0, np.inf
            for _ in range(100):
                p = np.exp(-d * precision)
                total = p.sum()
                entropy = np.log(total) + precision * (d @ p) / total
                if abs(entropy - target) < 1e-5:
                    break
                if entropy > target:  # too many neighbours: narrow down
                    low = precision
                    precision = precision * 2 if high == np.inf else (low + high) / 2
                else:
                    high = precision
                    precision = (low + high) / 2
            P[i, np.arange(n_samples) != i] = p / total
        return np.maximum((P + P.T) / (2 * n_samples), 1e-12)

    def fit_transform(self, X):
        n_samples = len(X)
        if self.perplexity >= n_samples:
            raise ValueError("perplexity must be less than the number of samples")
        P = self._neighbour_probabilities(X)
        Y = PCA(self.n_components).fit_transform(X)
        Y *= 1e-4 / Y[:, 0].std()

        exaggeration = 12
        learning_rate = max(n_samples / exaggeration / 4, 50)
        velocity, gains = np.zeros_like(Y), np.ones_like(Y)
        for step in range(self.n_iters):
            # Exaggerating P early on pulls neighbours into tight clusters.
            early = step < 250
            kernel = 1 / (1 + squared_distances(Y, Y))
            np.fill_diagonal(kernel, 0)
            Q = np.maximum(kernel / kernel.sum(), 1e-12)
            force = ((exaggeration if early else 1) * P - Q) * kernel
            gradient = 4 * (force.sum(axis=1)[:, None] * Y - force @ Y)

            # Per-value step sizes grow while the direction stays the same.
            same_direction = velocity * gradient < 0
            gains = np.where(same_direction, gains + 0.2, gains * 0.8)
            gains = np.maximum(gains, 0.01)
            momentum = 0.5 if early else 0.8
            velocity = momentum * velocity - learning_rate * gains * gradient
            Y += velocity
        return Y
