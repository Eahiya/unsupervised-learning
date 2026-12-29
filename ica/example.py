"""Run from the project root: python -m ica.example"""

import numpy as np
from sklearn.decomposition import FastICA

from ica.model import ICA


def recovery(sources, estimates):
    """Average correlation between each true signal and its best match."""
    n = sources.shape[1]
    correlation = np.corrcoef(sources.T, estimates.T)[:n, n:]
    return np.abs(correlation).max(axis=1).mean()


def main():
    t = np.linspace(0, 8, 2000)
    sources = np.column_stack(
        [np.sin(2 * t), np.sign(np.sin(3 * t)), (t * 1.3) % 1 - 0.5]
    )
    sources += np.random.default_rng(0).normal(0, 0.05, sources.shape)
    mixing = np.array([[1.0, 1.0, 1.0], [0.5, 2.0, 1.0], [1.5, 1.0, 2.0]])
    X = sources @ mixing.T

    ours = ICA(n_components=3).fit_transform(X)
    reference = FastICA(n_components=3, random_state=0).fit_transform(X)
    print("Correlation with the true signals (three mixed signals)")
    print(f"  from scratch: {recovery(sources, ours):.3f}")
    print(f"  scikit-learn: {recovery(sources, reference):.3f}")
    print(f"  before unmixing: {recovery(sources, X):.3f}")


if __name__ == "__main__":
    main()
