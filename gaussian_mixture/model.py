"""Gaussian mixture model, fitted with expectation-maximisation (EM).

The data is assumed to come from several Gaussian blobs. Unlike k-means, blobs
can be stretched and rotated, and each point gets a probability per cluster.
  E-step: compute how likely each point is to belong to each Gaussian.
  M-step: refit each Gaussian to the points, weighted by those probabilities.
"""

import numpy as np

from k_means.model import KMeans


class GaussianMixture:
    def __init__(self, n_components=3, n_iters=200, tol=1e-4, reg=1e-6, seed=0):
        self.n_components = n_components
        self.n_iters = n_iters
        self.tol = tol
        self.reg = reg  # added to variances so covariances stay invertible
        self.seed = seed

    def _log_joint(self, X):
        """log(weight_k * density_k(x)) for every point and component."""
        columns = []
        for weight, mean, cov in zip(self.weights, self.means, self.covariances):
            # With cov = L L^T, the Mahalanobis distance is ||L^-1 (x - mean)||^2.
            L = np.linalg.cholesky(cov)
            z = np.linalg.solve(L, (X - mean).T)
            log_det = 2 * np.log(np.diag(L)).sum()
            log_density = -0.5 * (
                X.shape[1] * np.log(2 * np.pi) + log_det + (z**2).sum(axis=0)
            )
            columns.append(np.log(weight) + log_density)
        return np.column_stack(columns)

    def _e_step(self, X):
        """Return each point's log-likelihood and component probabilities."""
        log_joint = self._log_joint(X)
        # Subtracting the maximum first avoids underflow in the exponential.
        top = log_joint.max(axis=1, keepdims=True)
        log_likelihood = top + np.log(
            np.exp(log_joint - top).sum(axis=1, keepdims=True)
        )
        return log_likelihood[:, 0], np.exp(log_joint - log_likelihood)

    def _m_step(self, X, resp):
        totals = resp.sum(axis=0) + 1e-10
        self.weights = totals / totals.sum()
        self.means = resp.T @ X / totals[:, None]
        self.covariances = []
        for k in range(self.n_components):
            diff = X - self.means[k]
            cov = (resp[:, k, None] * diff).T @ diff / totals[k]
            self.covariances.append(cov + self.reg * np.eye(X.shape[1]))

    def fit(self, X):
        labels = KMeans(self.n_components, seed=self.seed).fit_predict(X)
        self._m_step(X, np.eye(self.n_components)[labels])
        previous = -np.inf
        for _ in range(self.n_iters):
            log_likelihood, resp = self._e_step(X)
            self._m_step(X, resp)
            if log_likelihood.mean() - previous < self.tol:
                break
            previous = log_likelihood.mean()
        return self

    def predict_proba(self, X):
        return self._e_step(X)[1]

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)

    def fit_predict(self, X):
        return self.fit(X).predict(X)

    def score(self, X):
        """Average log-likelihood per point (higher is better)."""
        return self._e_step(X)[0].mean()
