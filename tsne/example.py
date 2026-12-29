"""Run from the project root: python -m tsne.example"""

import sklearn.manifold
from sklearn.datasets import load_digits
from sklearn.manifold import trustworthiness

from pca.model import PCA
from tsne.model import TSNE


def main():
    X, _ = load_digits(return_X_y=True)
    X = X[:500]

    ours = TSNE(perplexity=30).fit_transform(X)
    reference = sklearn.manifold.TSNE(perplexity=30, random_state=0).fit_transform(X)
    print("Trustworthiness: are neighbours on the map real? (500 digits)")
    print(f"  from scratch: {trustworthiness(X, ours):.3f}")
    print(f"  scikit-learn: {trustworthiness(X, reference):.3f}")
    print(f"  PCA baseline: {trustworthiness(X, PCA(2).fit_transform(X)):.3f}")


if __name__ == "__main__":
    main()
