"""Run from the project root: python -m kernel_pca.example"""

import sklearn.decomposition
from sklearn.datasets import make_circles
from sklearn.linear_model import LogisticRegression

from kernel_pca.model import KernelPCA


def main():
    X, y = make_circles(400, factor=0.3, noise=0.05, random_state=0)
    Z = KernelPCA(n_components=2, gamma=5).fit_transform(X)
    Z_ref = sklearn.decomposition.KernelPCA(
        n_components=2, kernel="rbf", gamma=5
    ).fit_transform(X)

    def separability(data):
        # How well can a straight line separate the two circles?
        return LogisticRegression().fit(data, y).score(data, y)

    print("Accuracy of a linear classifier (two circles)")
    print(f"  from scratch:    {separability(Z):.3f}")
    print(f"  scikit-learn:    {separability(Z_ref):.3f}")
    print(f"  without mapping: {separability(X):.3f}")


if __name__ == "__main__":
    main()
