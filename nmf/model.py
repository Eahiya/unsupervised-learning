"""Non-negative matrix factorisation (NMF): explain data as a sum of parts.

Finds X = W H (approximately) with no negative numbers. Rows of H are parts
and W says how much of each part a sample contains. Because parts can only be
added, never subtracted, they are often easy to interpret.

Training is by coordinate descent: with everything else fixed, the best value
for one part has a simple formula, and negative results are clipped to zero.
"""

import numpy as np


def _update(A, B, X):
    """Improve A, one row at a time, so that B @ A gets closer to X."""
    target, overlap = B.T @ X, B.T @ B
    for j in range(len(A)):
        step = (target[j] - overlap[j] @ A) / (overlap[j, j] + 1e-10)
        A[j] = np.maximum(0, A[j] + step)


class NMF:
    def __init__(self, n_components=10, n_iters=200, seed=0):
        self.n_components = n_components
        self.n_iters = n_iters
        self.seed = seed

    def fit_transform(self, X):
        """Learn the parts (self.components) and return the weights W."""
        if np.any(X < 0):
            raise ValueError("NMF needs non-negative data")
        rng = np.random.default_rng(self.seed)
        scale = np.sqrt(X.mean() / self.n_components)
        W = scale * rng.random((X.shape[0], self.n_components))
        H = scale * rng.random((self.n_components, X.shape[1]))
        for _ in range(self.n_iters):
            _update(H, W, X)
            _update(W.T, H.T, X.T)  # W.T is a view, so this changes W
        self.components = H
        return W

    def inverse_transform(self, W):
        return W @ self.components
