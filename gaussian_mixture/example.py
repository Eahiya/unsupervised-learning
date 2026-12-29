"""Run from the project root: python -m gaussian_mixture.example"""

import sklearn.mixture
from sklearn.datasets import load_iris
from sklearn.metrics import adjusted_rand_score

from gaussian_mixture.model import GaussianMixture


def main():
    # y is never shown to the models; it is only used to score the clusters.
    X, y = load_iris(return_X_y=True)

    ours = GaussianMixture(n_components=3).fit_predict(X)
    reference = sklearn.mixture.GaussianMixture(
        n_components=3, random_state=0
    ).fit_predict(X)
    print("Clustering, adjusted Rand index (iris)")
    print(f"  from scratch: {adjusted_rand_score(y, ours):.3f}")
    print(f"  scikit-learn: {adjusted_rand_score(y, reference):.3f}")


if __name__ == "__main__":
    main()
