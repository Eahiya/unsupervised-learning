# Unsupervised Learning from Scratch

Fifteen classic unsupervised learning algorithms implemented in NumPy and plain
Python. All but one are compared with scikit-learn on the same data; Apriori,
which scikit-learn does not include, is checked against a brute-force search.

Unsupervised learning finds structure in data that has no labels: groups,
simpler representations, unusual points and items that occur together. The code
is written for learning, so every model is short and starts with a plain
explanation of how it works.

This is the second part of a series:
[Supervised Learning](https://github.com/Eahiya/supervised-learning) ·
**Unsupervised Learning** ·
[Reinforcement Learning](https://github.com/Eahiya/reinforcement-learning) ·
[Deep Learning](https://github.com/Eahiya/deep-learning) ·
[Natural Language Processing](https://github.com/Eahiya/naturallanguage-processing) ·
[Computer Vision](https://github.com/Eahiya/computer-vision) ·
[Recommender Systems](https://github.com/Eahiya/recommender-systems) ·
[Time Series Forecasting](https://github.com/Eahiya/time-series-forecasting)

## Contents

- [Getting started](#getting-started)
- [Usage](#usage)
- [Algorithms](#algorithms)
- [Results](#results)
- [Project structure](#project-structure)
- [Testing](#testing)
- [Limitations](#limitations)
- [License](#license)

## Getting started

You need Python 3 and pip. The project was developed with Python 3.13,
NumPy 2.6 and scikit-learn 1.10.

```bash
git clone https://github.com/Eahiya/unsupervised-learning.git
cd unsupervised-learning
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The models need only NumPy. scikit-learn supplies the datasets, metrics and
reference models, and pytest runs the tests.

## Usage

Run all commands from the project root.

Run one algorithm's example, replacing the folder name as needed:

```bash
python -m k_means.example
```

Run every example:

```bash
python run_all.py
```

Use the models in your own code:

```python
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler

from k_means.model import KMeans
from pca.model import PCA

X = StandardScaler().fit_transform(load_wine().data)

labels = KMeans(n_clusters=3).fit_predict(X)  # a cluster number for each row
points = PCA(n_components=2).fit_transform(X)  # 2-D coordinates for plotting
print(labels[:5], points.shape)
```

Inputs are NumPy arrays of shape `(n_samples, n_features)`, except for Apriori,
which takes a list of sets. The main methods are:

| Models | Methods |
|---|---|
| Clustering | `fit_predict(X)`; k-means, mean shift and Gaussian mixture also have `fit` and `predict` for new data |
| PCA, kernel PCA, ICA | `fit`, `transform`, `fit_transform` |
| NMF, t-SNE | `fit_transform` |
| Autoencoder | `fit`, `transform`, `inverse_transform` |
| Isolation forest | `fit`, `predict`, `anomaly_score` |
| Local outlier factor | `fit_predict`, `anomaly_score` |
| Apriori | `fit`, then `itemsets` and `rules()` |

## Algorithms

### Clustering

| Algorithm | Idea | Finds the number of clusters? | Main parameters |
|---|---|---|---|
| [K-means](k_means/model.py) | Assign points to the nearest of k centres | No | `n_clusters`, `n_init` |
| [Hierarchical clustering](hierarchical_clustering/model.py) | Merge the closest groups, bottom-up | No | `n_clusters`, `linkage` |
| [DBSCAN](dbscan/model.py) | Grow clusters through dense regions and mark noise | Yes | `eps`, `min_samples` |
| [Mean shift](mean_shift/model.py) | Move points uphill to density peaks | Yes | `bandwidth` |
| [Gaussian mixture](gaussian_mixture/model.py) | Fit overlapping Gaussian blobs with EM | No | `n_components` |
| [Spectral clustering](spectral_clustering/model.py) | Cluster by connections in a similarity graph | No | `n_clusters`, `gamma` |

### Dimensionality reduction

| Algorithm | Idea | Typical use | Main parameters |
|---|---|---|---|
| [PCA](pca/model.py) | Keep the directions with the most variance | Compression, preprocessing | `n_components` |
| [Kernel PCA](kernel_pca/model.py) | PCA in a curved feature space | Non-linear structure | `n_components`, `gamma` |
| [ICA](ica/model.py) | Separate mixed, independent signals | Audio and sensor signals | `n_components` |
| [NMF](nmf/model.py) | Build data by adding non-negative parts | Images, text topics | `n_components` |
| [t-SNE](tsne/model.py) | Keep neighbours together on a 2-D map | Visualisation | `perplexity`, `n_iters` |
| [Autoencoder](autoencoder/model.py) | A neural network that compresses its input | Non-linear compression | `code_size`, `hidden`, `epochs` |

### Anomaly detection

| Algorithm | Idea | Main parameters |
|---|---|---|
| [Isolation forest](isolation_forest/model.py) | Unusual points are separated by few random splits | `n_trees`, `contamination` |
| [Local outlier factor](local_outlier_factor/model.py) | Outliers are in sparser spots than their neighbours | `k`, `contamination` |

### Association rules

| Algorithm | Idea | Main parameters |
|---|---|---|
| [Apriori](apriori/model.py) | Build frequent itemsets from smaller frequent ones | `min_support`, `min_confidence` |

## Results

These are the scores printed by `python run_all.py`. Scores may vary slightly
between library versions.

### Clustering

The adjusted Rand index compares the clusters with the true groups: 1 is a
perfect match and 0 is no better than chance. The true labels are used only for
scoring, never for fitting.

| Algorithm | Dataset | From scratch | scikit-learn |
|---|---|---:|---:|
| K-means | Wine | 0.897 | 0.897 |
| Hierarchical clustering (Ward) | Wine | 0.790 | 0.790 |
| Gaussian mixture | Iris | 0.904 | 0.904 |
| Mean shift | Four blobs | 0.946 | 0.946 |
| DBSCAN | Two moons | 1.000 | 1.000 |
| Spectral clustering | Two moons | 1.000 | 1.000 |

### Dimensionality reduction

| Algorithm | Dataset | Measure | From scratch | scikit-learn |
|---|---|---|---:|---:|
| PCA | Digits | Variance kept by 10 of 64 dimensions (higher is better) | 0.738 | 0.738 |
| Kernel PCA | Two circles | Accuracy of a linear classifier (higher is better) | 1.000 | 1.000 |
| ICA | Three mixed signals | Correlation with the true signals (higher is better) | 0.999 | 0.999 |
| t-SNE | 500 digits | Trustworthiness of map neighbours (higher is better) | 0.996 | 0.996 |
| NMF | Digits | Relative reconstruction error (lower is better) | 0.260 | 0.258 |
| Autoencoder | Digits | Reconstruction error on test data (lower is better) | 0.0173 | 0.0247 |

scikit-learn has no autoencoder, so the reference is an `MLPRegressor` trained
to reproduce its input. It is not a like-for-like comparison: `MLPRegressor`
also applies ReLU to the code layer, which limits what the code can store. PCA
with the same code size scores 0.0253.

### Anomaly detection

ROC AUC for finding 20 malignant samples hidden among 357 benign ones in the
breast cancer dataset, where 1 is perfect and 0.5 is random guessing.

| Algorithm | From scratch | scikit-learn |
|---|---:|---:|
| Isolation forest | 0.963 | 0.962 |
| Local outlier factor | 0.955 | 0.955 |

## Project structure

```text
unsupervised-learning/
├── k_means/                One folder per algorithm, all laid out like this
│   ├── model.py            The algorithm, with a short explanation at the top
│   └── example.py          Runs it on a dataset and prints the results
├── ...
├── tests/
│   └── test_models.py      Checks for every model
├── distances.py            Distance function shared by several models
├── run_all.py              Runs every example
└── requirements.txt
```

Some models build on others: Gaussian mixture and spectral clustering use
k-means, and t-SNE starts from a PCA projection.

## Testing

```bash
python -m pytest
```

- Models with a well-defined answer, such as PCA, DBSCAN and hierarchical
  clustering, must reproduce scikit-learn's results.
- Models that start from random values, such as k-means, NMF and t-SNE, must
  reach a similar quality.
- Other tests check the autoencoder's gradients numerically, compare Apriori
  with a brute-force search, and confirm that ICA recovers known signals.

## Limitations

- The code favours clarity over speed. Use scikit-learn or a similar library
  for production work.
- Hierarchical clustering, DBSCAN, mean shift, spectral clustering, kernel PCA,
  t-SNE and local outlier factor compare every pair of points, so they suit up
  to a few thousand rows. Hierarchical clustering is the slowest.
- Most inputs are not validated, and missing values and categorical features
  are not handled.
- Most of these models are sensitive to units. Scale the features first, for
  example with `StandardScaler`, when they are measured differently. NMF needs
  non-negative data, so use `MinMaxScaler` there.

## License

Released under the [MIT License](LICENSE).
