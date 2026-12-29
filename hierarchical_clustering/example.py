"""Run from the project root: python -m hierarchical_clustering.example"""

import sklearn.cluster
from sklearn.datasets import load_wine
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

from hierarchical_clustering.model import HierarchicalClustering


def main():
    # y is never shown to the models; it is only used to score the clusters.
    X, y = load_wine(return_X_y=True)
    X = StandardScaler().fit_transform(X)

    ours = HierarchicalClustering(n_clusters=3, linkage="ward").fit_predict(X)
    reference = sklearn.cluster.AgglomerativeClustering(
        n_clusters=3, linkage="ward"
    ).fit_predict(X)
    print("Clustering, adjusted Rand index (wine)")
    print(f"  from scratch: {adjusted_rand_score(y, ours):.3f}")
    print(f"  scikit-learn: {adjusted_rand_score(y, reference):.3f}")


if __name__ == "__main__":
    main()
