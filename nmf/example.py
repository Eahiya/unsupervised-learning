"""Run from the project root: python -m nmf.example"""

import numpy as np
import sklearn.decomposition
from sklearn.datasets import load_digits

from nmf.model import NMF


def main():
    X, _ = load_digits(return_X_y=True)

    model = NMF(n_components=16)
    ours = model.inverse_transform(model.fit_transform(X))
    reference = sklearn.decomposition.NMF(n_components=16, max_iter=1000)
    rebuilt = reference.inverse_transform(reference.fit_transform(X))
    size = np.linalg.norm(X)
    print("Relative reconstruction error, lower is better (digits, 16 parts)")
    print(f"  from scratch: {np.linalg.norm(X - ours) / size:.3f}")
    print(f"  scikit-learn: {np.linalg.norm(X - rebuilt) / size:.3f}")


if __name__ == "__main__":
    main()
