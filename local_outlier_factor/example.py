"""Run from the project root: python -m local_outlier_factor.example"""

import numpy as np
import sklearn.neighbors
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from local_outlier_factor.model import LocalOutlierFactor


def main():
    X, y = load_breast_cancer(return_X_y=True)
    # Treat benign samples as normal and hide 20 malignant ones among them.
    X = StandardScaler().fit_transform(np.vstack([X[y == 1], X[y == 0][:20]]))
    is_anomaly = np.r_[np.zeros(np.sum(y == 1)), np.ones(20)]

    ours = LocalOutlierFactor(k=20).anomaly_score(X)
    reference = -(
        sklearn.neighbors.LocalOutlierFactor(n_neighbors=20)
        .fit(X)
        .negative_outlier_factor_
    )
    print("Anomaly detection, ROC AUC (breast cancer, 20 hidden cases)")
    print(f"  from scratch: {roc_auc_score(is_anomaly, ours):.3f}")
    print(f"  scikit-learn: {roc_auc_score(is_anomaly, reference):.3f}")


if __name__ == "__main__":
    main()
