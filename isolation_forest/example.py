"""Run from the project root: python -m isolation_forest.example"""

import numpy as np
import sklearn.ensemble
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from isolation_forest.model import IsolationForest


def main():
    X, y = load_breast_cancer(return_X_y=True)
    # Treat benign samples as normal and hide 20 malignant ones among them.
    X = StandardScaler().fit_transform(np.vstack([X[y == 1], X[y == 0][:20]]))
    is_anomaly = np.r_[np.zeros(np.sum(y == 1)), np.ones(20)]

    ours = IsolationForest().fit(X).anomaly_score(X)
    reference = (
        -sklearn.ensemble.IsolationForest(random_state=0).fit(X).score_samples(X)
    )
    print("Anomaly detection, ROC AUC (breast cancer, 20 hidden cases)")
    print(f"  from scratch: {roc_auc_score(is_anomaly, ours):.3f}")
    print(f"  scikit-learn: {roc_auc_score(is_anomaly, reference):.3f}")


if __name__ == "__main__":
    main()
