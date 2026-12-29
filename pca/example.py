"""Run from the project root: python -m pca.example"""

import numpy as np
import sklearn.decomposition
from sklearn.datasets import load_digits

from pca.model import PCA


def main():
    X, _ = load_digits(return_X_y=True)

    ours = PCA(n_components=10).fit(X)
    reference = sklearn.decomposition.PCA(n_components=10).fit(X)
    print("Variance kept by 10 of 64 dimensions (digits)")
    print(f"  from scratch: {np.sum(ours.explained_variance_ratio):.3f}")
    print(f"  scikit-learn: {np.sum(reference.explained_variance_ratio_):.3f}")


if __name__ == "__main__":
    main()
