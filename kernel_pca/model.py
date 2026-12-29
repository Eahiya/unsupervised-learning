"""Kernel PCA: PCA that can follow curves.

An RBF kernel compares points as if they had been mapped into a much
higher-dimensional space. PCA is then done there, using only the kernel
values, so the mapping itself is never computed.
"""

import numpy as np

from distances import squared_distances


class KernelPCA:
    def __init__(self, n_components=2, gamma=1.0):
        self.n_components = n_components
        self.gamma = gamma

    def _kernel(self, X):
        return np.exp(-self.gamma * squared_distances(X, self.X))

    def fit(self, X):
        self.X = X
        K = self._kernel(X)
        self.column_means, self.overall_mean = K.mean(axis=0), K.mean()
        values, vectors = np.linalg.eigh(self._centre(K))
        # eigh sorts ascending, so reverse to put the largest first.
        values = values[::-1][: self.n_components]
        vectors = vectors[:, ::-1][:, : self.n_components]
        self.projection = vectors / np.sqrt(np.maximum(values, 1e-12))
        return self

    def _centre(self, K):
        """Centre the data in the kernel's space, as PCA requires."""
        row_means = K.mean(axis=1, keepdims=True)
        return K - row_means - self.column_means + self.overall_mean

    def transform(self, X):
        return self._centre(self._kernel(X)) @ self.projection

    def fit_transform(self, X):
        return self.fit(X).transform(X)
