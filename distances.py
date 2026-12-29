"""Distance helper shared by several algorithms."""

import numpy as np


def squared_distances(A, B):
    """Squared Euclidean distance between every row of A and every row of B."""
    # (a - b)^2 = a^2 - 2ab + b^2; rounding can give tiny negatives, so clip.
    distances = (A**2).sum(axis=1)[:, None] - 2 * A @ B.T + (B**2).sum(axis=1)
    return np.maximum(distances, 0)
