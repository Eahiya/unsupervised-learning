"""Check each from-scratch model, mostly against scikit-learn.

Run from the project root: python -m pytest
"""

from itertools import combinations

import numpy as np
import pytest
from sklearn import cluster, datasets, decomposition, ensemble, manifold, mixture
from sklearn import neighbors as sk_neighbors
from sklearn.metrics import adjusted_rand_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from apriori.model import Apriori
from autoencoder.model import Autoencoder
from dbscan.model import DBSCAN
from gaussian_mixture.model import GaussianMixture
from hierarchical_clustering.model import HierarchicalClustering
from ica.model import ICA
from isolation_forest.model import IsolationForest
from k_means.model import KMeans
from kernel_pca.model import KernelPCA
from local_outlier_factor.model import LocalOutlierFactor
from mean_shift.model import MeanShift
from nmf.model import NMF
from pca.model import PCA
from spectral_clustering.model import SpectralClustering
from tsne.model import TSNE


@pytest.fixture
def wine():
    return StandardScaler().fit_transform(datasets.load_wine().data)


@pytest.fixture
def moons():
    return datasets.make_moons(300, noise=0.05, random_state=0)


@pytest.fixture
def digits():
    return datasets.load_digits().data


def same_clusters(a, b):
    """True if two labelings group the points identically."""
    return adjusted_rand_score(a, b) == 1


def test_k_means_is_as_tight_as_sklearn(wine):
    reference = cluster.KMeans(3, n_init=10, random_state=0).fit(wine)
    assert KMeans(3).fit(wine).inertia <= reference.inertia_ * 1.001


def test_k_means_handles_duplicate_points():
    X = np.repeat([[0.0, 0.0], [1.0, 1.0]], 5, axis=0)
    model = KMeans(3).fit(X)
    assert np.isfinite(model.centres).all() and model.inertia == 0


@pytest.mark.parametrize("linkage", ["single", "complete", "average", "ward"])
def test_hierarchical_matches_sklearn(wine, linkage):
    ours = HierarchicalClustering(3, linkage).fit_predict(wine)
    reference = cluster.AgglomerativeClustering(3, linkage=linkage).fit_predict(wine)
    assert same_clusters(ours, reference)


@pytest.mark.parametrize("eps", [0.1, 0.2])
def test_dbscan_matches_sklearn(moons, eps):
    X, _ = moons
    reference = cluster.DBSCAN(eps=eps, min_samples=5).fit_predict(X)
    np.testing.assert_array_equal(DBSCAN(eps, 5).fit_predict(X), reference)


def test_mean_shift_matches_sklearn():
    X, _ = datasets.make_blobs(300, centers=4, cluster_std=0.8, random_state=0)
    ours = MeanShift(2.0).fit_predict(X)
    reference = cluster.MeanShift(bandwidth=2.0).fit_predict(X)
    assert adjusted_rand_score(ours, reference) > 0.98


def test_gaussian_mixture_fits_as_well_as_sklearn():
    X = datasets.load_iris().data
    model = GaussianMixture(3).fit(X)
    reference = mixture.GaussianMixture(3, random_state=0).fit(X)
    assert model.score(X) >= reference.score(X) - 0.01
    np.testing.assert_allclose(model.predict_proba(X).sum(axis=1), 1)


def test_spectral_clustering_separates_moons(moons):
    X, y = moons
    assert same_clusters(SpectralClustering(2, gamma=30).fit_predict(X), y)
    # K-means cannot do this, which is the point of the algorithm.
    assert adjusted_rand_score(KMeans(2).fit_predict(X), y) < 0.5


def test_pca_matches_sklearn(wine):
    ours = PCA(3).fit(wine)
    reference = decomposition.PCA(3).fit(wine)
    np.testing.assert_allclose(
        ours.explained_variance_ratio, reference.explained_variance_ratio_
    )
    # The sign of a component is arbitrary.
    np.testing.assert_allclose(
        np.abs(ours.transform(wine)), np.abs(reference.transform(wine)), atol=1e-8
    )


def test_kernel_pca_matches_sklearn(wine):
    train, test = wine[:120], wine[120:]
    ours = KernelPCA(2, gamma=0.05).fit(train)
    reference = decomposition.KernelPCA(2, kernel="rbf", gamma=0.05).fit(train)
    np.testing.assert_allclose(
        np.abs(ours.transform(test)), np.abs(reference.transform(test)), atol=1e-6
    )


def test_ica_recovers_mixed_signals():
    t = np.linspace(0, 8, 2000)
    sources = np.column_stack([np.sin(2 * t), np.sign(np.sin(3 * t))])
    mixed = sources @ np.array([[1.0, 0.5], [0.7, 2.0]])
    estimates = ICA(2).fit_transform(mixed)
    correlation = np.abs(np.corrcoef(sources.T, estimates.T)[:2, 2:])
    assert correlation.max(axis=1).min() > 0.98


def test_nmf_error_close_to_sklearn(digits):
    model = NMF(16)
    W = model.fit_transform(digits)
    assert W.min() >= 0 and model.components.min() >= 0
    reference = decomposition.NMF(16, max_iter=1000).fit(digits)
    error = np.linalg.norm(digits - model.inverse_transform(W))
    assert error <= reference.reconstruction_err_ * 1.03


def test_tsne_keeps_neighbours_together(digits):
    X = digits[:300]
    ours = manifold.trustworthiness(X, TSNE(n_iters=600).fit_transform(X))
    reference = manifold.TSNE(random_state=0).fit_transform(X)
    assert ours >= manifold.trustworthiness(X, reference) - 0.02


def test_autoencoder_beats_pca(digits):
    train, test = digits[:1400] / 16, digits[1400:] / 16

    def error(model):
        rebuilt = model.inverse_transform(model.transform(test))
        return np.mean((test - rebuilt) ** 2)

    assert error(Autoencoder(8).fit(train)) < error(PCA(8).fit(train))


def test_autoencoder_gradients():
    X = np.random.default_rng(0).normal(size=(6, 4))
    model = Autoencoder(code_size=2, hidden=5, epochs=1).fit(X)

    def loss():
        return np.mean((model.inverse_transform(model.transform(X)) - X) ** 2)

    grads = model._gradients(X)
    for param, grad in zip(model.weights + model.biases, grads):
        for index in np.ndindex(param.shape):
            original = param[index]
            param[index] = original + 1e-6
            up = loss()
            param[index] = original - 1e-6
            down = loss()
            param[index] = original
            assert grad[index] == pytest.approx((up - down) / 2e-6, abs=1e-6)


@pytest.fixture
def anomalies():
    X, y = datasets.load_breast_cancer(return_X_y=True)
    X = StandardScaler().fit_transform(np.vstack([X[y == 1], X[y == 0][:20]]))
    return X, np.r_[np.zeros(np.sum(y == 1)), np.ones(20)]


def test_isolation_forest_close_to_sklearn(anomalies):
    X, y = anomalies
    model = IsolationForest(contamination=0.05).fit(X)
    reference = -ensemble.IsolationForest(random_state=0).fit(X).score_samples(X)
    assert (
        roc_auc_score(y, model.anomaly_score(X)) >= roc_auc_score(y, reference) - 0.03
    )
    assert np.mean(model.predict(X) == -1) == pytest.approx(0.05, abs=0.01)


def test_local_outlier_factor_matches_sklearn(anomalies):
    X, _ = anomalies
    reference = sk_neighbors.LocalOutlierFactor(20).fit(X).negative_outlier_factor_
    np.testing.assert_allclose(LocalOutlierFactor(20).anomaly_score(X), -reference)


def test_apriori_matches_brute_force():
    rng = np.random.default_rng(0)
    items = list("abcdef")
    baskets = [{i for i in items if rng.random() < 0.6} for _ in range(60)]

    def support(itemset):
        return sum(set(itemset) <= b for b in baskets) / len(baskets)

    expected = {
        frozenset(c): support(c)
        for size in range(1, 7)
        for c in combinations(items, size)
        if support(c) >= 0.2
    }
    model = Apriori(0.2, 0.6).fit(baskets)
    assert model.itemsets == expected
    assert model.rules()
    for rule in model.rules():
        both = support(rule["if"] + rule["then"])
        assert rule["confidence"] == pytest.approx(both / support(rule["if"]))
        assert rule["lift"] == pytest.approx(
            both / support(rule["if"]) / support(rule["then"])
        )
