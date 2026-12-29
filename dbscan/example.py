"""Run from the project root: python -m dbscan.example"""

import sklearn.cluster
from sklearn.datasets import make_moons
from sklearn.metrics import adjusted_rand_score

from dbscan.model import DBSCAN


def main():
    # y is never shown to the models; it is only used to score the clusters.
    X, y = make_moons(300, noise=0.05, random_state=0)

    ours = DBSCAN(eps=0.2, min_samples=5).fit_predict(X)
    reference = sklearn.cluster.DBSCAN(eps=0.2, min_samples=5).fit_predict(X)
    print("Clustering, adjusted Rand index (two moons)")
    print(f"  from scratch: {adjusted_rand_score(y, ours):.3f}")
    print(f"  scikit-learn: {adjusted_rand_score(y, reference):.3f}")


if __name__ == "__main__":
    main()
