"""Spectral clustering: cluster by connectivity rather than by distance.

Points form a graph whose edges are strong between close neighbours. The top
eigenvectors of the normalised graph give each point new coordinates in which
connected groups sit close together. K-means then finds those groups, so
curved and interlocking shapes can be separated.
"""

import numpy as np

from distances import squared_distances
from k_means.model import KMeans


class SpectralClustering:
    def __init__(self, n_clusters=2, gamma=1.0, seed=0):
        self.n_clusters = n_clusters
        self.gamma = gamma  # larger values connect only closer points
        self.seed = seed

    def fit_predict(self, X):
        affinity = np.exp(-self.gamma * squared_distances(X, X))
        scale = 1 / np.sqrt(affinity.sum(axis=1))
        normalised = affinity * scale[:, None] * scale
        # eigh sorts eigenvalues in ascending order, so take the last ones.
        embedding = np.linalg.eigh(normalised)[1][:, -self.n_clusters :]
        embedding /= np.linalg.norm(embedding, axis=1, keepdims=True) + 1e-12
        return KMeans(self.n_clusters, seed=self.seed).fit_predict(embedding)
