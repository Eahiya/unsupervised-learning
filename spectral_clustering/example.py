"""Run from the project root: python -m spectral_clustering.example"""

import sklearn.cluster
from sklearn.datasets import make_moons
from sklearn.metrics import adjusted_rand_score

from spectral_clustering.model import SpectralClustering


def main():
    # y is never shown to the models; it is only used to score the clusters.
    X, y = make_moons(300, noise=0.05, random_state=0)

    ours = SpectralClustering(n_clusters=2, gamma=30).fit_predict(X)
    reference = sklearn.cluster.SpectralClustering(
        n_clusters=2, gamma=30, random_state=0
    ).fit_predict(X)
    print("Clustering, adjusted Rand index (two moons)")
    print(f"  from scratch: {adjusted_rand_score(y, ours):.3f}")
    print(f"  scikit-learn: {adjusted_rand_score(y, reference):.3f}")


if __name__ == "__main__":
    main()
