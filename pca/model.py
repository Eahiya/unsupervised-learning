"""Principal component analysis (PCA): keep the directions that vary most.

The data is centred and rotated onto new axes, ordered by how much variance
they capture. Keeping the first few compresses the data with the smallest
possible squared error. The axes come from the singular value decomposition.
"""

import numpy as np


class PCA:
    def __init__(self, n_components=2):
        self.n_components = n_components

    def fit(self, X):
        self.mean = X.mean(axis=0)
        _, S, Vt = np.linalg.svd(X - self.mean, full_matrices=False)
        self.components = Vt[: self.n_components]
        variance = S**2
        self.explained_variance_ratio = (variance / variance.sum())[: self.n_components]
        return self

    def transform(self, X):
        return (X - self.mean) @ self.components.T

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def inverse_transform(self, Z):
        """Map compressed data back to the original space."""
        return Z @ self.components + self.mean
