"""Agglomerative hierarchical clustering: merge the closest groups, bottom-up.

Every point starts as its own cluster. The two closest clusters are merged
again and again until n_clusters remain. The linkage defines "closest":
  "single"   - distance between the nearest members
  "complete" - distance between the farthest members
  "average"  - average distance between members
  "ward"     - the merge that increases within-cluster variance the least
"""

import numpy as np

from distances import squared_distances


class HierarchicalClustering:
    def __init__(self, n_clusters=3, linkage="ward"):
        if linkage not in ("single", "complete", "average", "ward"):
            raise ValueError("linkage must be single, complete, average or ward")
        self.n_clusters = n_clusters
        self.linkage = linkage

    def _merged_distance(self, d_i, d_j, d_ij, n_i, n_j, sizes):
        """Distance from every cluster to the union of clusters i and j."""
        if self.linkage == "single":
            return np.minimum(d_i, d_j)
        if self.linkage == "complete":
            return np.maximum(d_i, d_j)
        if self.linkage == "average":
            return (n_i * d_i + n_j * d_j) / (n_i + n_j)
        total = n_i + n_j + sizes
        return ((n_i + sizes) * d_i + (n_j + sizes) * d_j - sizes * d_ij) / total

    def fit_predict(self, X):
        n_samples = len(X)
        D = squared_distances(X, X)
        if self.linkage != "ward":  # Ward's update works on squared distances
            D = np.sqrt(D)
        np.fill_diagonal(D, np.inf)
        labels = np.arange(n_samples)
        sizes = np.ones(n_samples)

        for _ in range(n_samples - self.n_clusters):
            i, j = np.unravel_index(D.argmin(), D.shape)
            merged = self._merged_distance(
                D[i], D[j], D[i, j], sizes[i], sizes[j], sizes
            )
            # Cluster i becomes the union; cluster j is switched off.
            D[i], D[:, i] = merged, merged
            D[i, i] = np.inf
            D[j], D[:, j] = np.inf, np.inf
            sizes[i] += sizes[j]
            labels[labels == j] = i

        return np.unique(labels, return_inverse=True)[1]  # renumber from 0
