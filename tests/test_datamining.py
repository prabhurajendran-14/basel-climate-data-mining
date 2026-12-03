import numpy as np
import pandas as pd
from sklearn.datasets import make_blobs

from datamining import classification, clustering


def _fake_climate(n=300, seed=0):
    rng = np.random.default_rng(seed)
    centres, _ = make_blobs(n_samples=n, centers=3, n_features=18, cluster_std=1.0, random_state=seed)
    return pd.DataFrame(centres + rng.normal(0, 0.1, centres.shape), columns=clustering.COLUMNS)


def test_select_features_drops_min_and_max():
    kept = clustering.select_features(_fake_climate()).columns
    assert len(kept) == 8
    assert not any("(Min)" in c or "(Max)" in c for c in kept)


def test_clustering_recovers_three_blobs():
    result = clustering.run(_fake_climate(), k_range=range(2, 6))
    assert result.embedding.shape == (300, 2)
    km = next(v for k, v in result.labels.items() if k.startswith("k-means"))
    assert len(set(km)) == 3
    assert {"silhouette", "davies_bouldin"} <= set(result.scores.columns)


def test_profile_has_one_row_per_cluster():
    df = _fake_climate()
    labels = np.repeat([0, 1, 2], 100)
    prof = clustering.profile(df, labels)
    assert list(prof.index) == [0, 1, 2]
    assert prof["days"].sum() == 300


def test_classification_cv_on_separable_objects(tmp_path):
    rng = np.random.default_rng(1)
    small = np.c_[rng.integers(1, 15, 60), rng.integers(10, 40, 60)]
    large = np.c_[rng.integers(30, 55, 60), rng.integers(50, 110, 60)]
    wl = np.vstack([small, large])
    pd.DataFrame(np.c_[wl, wl[:, 0] * wl[:, 1]]).to_csv(tmp_path / "WLA.csv", header=False, index=False)
    pd.Series([1] * 60 + [2] * 60).to_csv(tmp_path / "Labels.csv", header=False, index=False)

    X, y = classification.load_objects(tmp_path / "WLA.csv", tmp_path / "Labels.csv")
    scores = classification.evaluate(X, y, repeats=1)
    assert len(scores) == 5
    assert (scores["accuracy_mean"] > 0.95).all()
