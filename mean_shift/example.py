"""Run from the project root: python -m mean_shift.example"""

import sklearn.cluster
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score

from mean_shift.model import MeanShift


def main():
    # y is never shown to the models; it is only used to score the clusters.
    X, y = make_blobs(300, centers=4, cluster_std=0.8, random_state=0)

    ours = MeanShift(bandwidth=1.5).fit_predict(X)
    reference = sklearn.cluster.MeanShift(bandwidth=1.5).fit_predict(X)
    print("Clustering, adjusted Rand index (four blobs)")
    print(f"  from scratch: {adjusted_rand_score(y, ours):.3f}")
    print(f"  scikit-learn: {adjusted_rand_score(y, reference):.3f}")
    print(f"  clusters found: {len(set(ours))}")


if __name__ == "__main__":
    main()
