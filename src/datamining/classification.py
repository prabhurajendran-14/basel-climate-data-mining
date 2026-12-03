"""Classifying moving objects (car vs motorbike) from bounding-box features.

Each row is an object detected in a background-subtracted video frame:
bounding-box width, length and area. Labels: 1 and 2 for the two objects.

With 188 samples a single 80/20 split (38 test rows) is noisy, so models are
compared with repeated stratified 5-fold cross-validation. Scaling and PCA sit
inside each pipeline so they are fitted on training folds only.
"""

from __future__ import annotations

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def load_objects(features_path, labels_path) -> tuple[pd.DataFrame, pd.Series]:
    X = pd.read_csv(features_path, header=None, names=["Width", "Length", "Area"])
    y = pd.read_csv(labels_path, header=None, names=["Label"])["Label"]
    return X, y


def models(seed: int = 42) -> dict:
    return {
        "SVM (RBF), 1 PCA component": make_pipeline(StandardScaler(), PCA(n_components=1), SVC()),
        "SVM (RBF), all features": make_pipeline(StandardScaler(), SVC()),
        "Logistic regression, 1 PCA component": make_pipeline(
            StandardScaler(), PCA(n_components=1), LogisticRegression()
        ),
        "Logistic regression, area only": make_pipeline(
            StandardScaler(), LogisticRegression()
        ),  # used with X[["Area"]]
        "Random forest, all features": RandomForestClassifier(n_estimators=200, random_state=seed),
    }


def evaluate(X: pd.DataFrame, y: pd.Series, seed: int = 42, repeats: int = 10) -> pd.DataFrame:
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=seed)
    rows = {}
    for name, model in models(seed).items():
        features = X[["Area"]] if "area only" in name else X
        scores = cross_validate(model, features, y, cv=cv, scoring=["accuracy", "f1_macro"])
        rows[name] = {
            "accuracy_mean": scores["test_accuracy"].mean(),
            "accuracy_sd": scores["test_accuracy"].std(),
            "macro_f1_mean": scores["test_f1_macro"].mean(),
            "folds": len(scores["test_accuracy"]),
        }
    return pd.DataFrame(rows).T.round(4)
