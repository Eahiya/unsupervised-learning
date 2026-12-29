"""Run from the project root: python -m autoencoder.example"""

import warnings

import numpy as np
from sklearn.datasets import load_digits
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor

from autoencoder.model import Autoencoder
from pca.model import PCA


def main():
    X, _ = load_digits(return_X_y=True)
    X_train, X_test = train_test_split(X / 16, test_size=0.2, random_state=0)

    ours = Autoencoder(code_size=8).fit(X_train)
    # scikit-learn has no autoencoder, but a regressor trained to output its own
    # input is one.
    reference = MLPRegressor(
        hidden_layer_sizes=(64, 8, 64),
        batch_size=64,
        max_iter=100,
        tol=0,
        random_state=0,
    )
    # Both networks train for 100 epochs, so ignore the request for more.
    warnings.simplefilter("ignore", ConvergenceWarning)
    reference.fit(X_train, X_train)
    pca = PCA(8).fit(X_train)

    def error(rebuilt):
        return np.mean((X_test - rebuilt) ** 2)

    print("Reconstruction error on test data, lower is better (digits, 64 to 8)")
    print(
        f"  from scratch: {error(ours.inverse_transform(ours.transform(X_test))):.4f}"
    )
    print(f"  scikit-learn: {error(reference.predict(X_test)):.4f}")
    print(f"  PCA baseline: {error(pca.inverse_transform(pca.transform(X_test))):.4f}")


if __name__ == "__main__":
    main()
