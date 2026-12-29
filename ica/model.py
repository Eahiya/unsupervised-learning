"""Independent component analysis (FastICA): unmix blended signals.

Think of several microphones that each record a mix of the same speakers. ICA
recovers the speakers by looking for directions that are as non-Gaussian as
possible, because mixing signals makes them look more Gaussian. The order,
sign and scale of the recovered signals cannot be determined.
"""

import numpy as np


def _decorrelate(W):
    """Closest matrix to W whose rows are orthonormal."""
    U, _, Vt = np.linalg.svd(W)
    return U @ Vt


class ICA:
    def __init__(self, n_components=2, n_iters=500, tol=1e-6, seed=0):
        self.n_components = n_components
        self.n_iters = n_iters
        self.tol = tol
        self.seed = seed

    def fit(self, X):
        n_samples = len(X)
        self.mean = X.mean(axis=0)
        # Whitening: rotate and rescale so features are uncorrelated.
        _, S, Vt = np.linalg.svd(X - self.mean, full_matrices=False)
        k = self.n_components
        whitening = Vt[:k] / S[:k, None] * np.sqrt(n_samples)
        Z = (X - self.mean) @ whitening.T

        rng = np.random.default_rng(self.seed)
        W = _decorrelate(rng.normal(size=(k, k)))
        for _ in range(self.n_iters):
            # Newton-like step that increases non-Gaussianity (using tanh).
            G = np.tanh(Z @ W.T)
            slope = (1 - G**2).mean(axis=0)
            W_new = _decorrelate(G.T @ Z / n_samples - slope[:, None] * W)
            # Converged when each direction is unchanged, ignoring its sign.
            change = np.abs(np.abs((W_new * W).sum(axis=1)) - 1).max()
            W = W_new
            if change < self.tol:
                break
        self.unmixing = W @ whitening
        return self

    def transform(self, X):
        return (X - self.mean) @ self.unmixing.T

    def fit_transform(self, X):
        return self.fit(X).transform(X)
