"""Clustering daily climate records for Basel (2010–2019, summer and winter days).

Pipeline: drop the highly correlated min/max columns, standardise, project to
two principal components, then compare k-means, a Gaussian mixture and DBSCAN.
The number of clusters is chosen by silhouette score (k-means) and
Davies–Bouldin index (GMM), and each method is then refitted with its chosen
setting. (The 2023 coursework plotted the last setting tried, k = 9, rather
than the chosen one.)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

COLUMNS = [
    "Temperature (Min)", "Temperature (Max)", "Temperature (Mean)",
    "Relative Humidity (Min)", "Relative Humidity (Max)", "Relative Humidity (Mean)",
    "Sea Level Pressure (Min)", "Sea Level Pressure (Max)", "Sea Level Pressure (Mean)",
    "Precipitation Total", "Snowfall Amount", "Sunshine Duration",
    "Wind Gust (Min)", "Wind Gust (Max)", "Wind Gust (Mean)",
    "Wind Speed (Min)", "Wind Speed (Max)", "Wind Speed (Mean)",
]  # fmt: skip


def load_climate(path) -> pd.DataFrame:
    return pd.read_csv(path, header=None, names=COLUMNS)


def select_features(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the daily means and single-value measures.

    Daily min and max are strongly correlated with the daily mean
    (Spearman |rho| > 0.8 for temperature, pressure and wind), so they add
    little but noise and extra weight to those variables.
    """
    return df[[c for c in df.columns if "(Min)" not in c and "(Max)" not in c]]


@dataclass
class ClusteringResult:
    embedding: np.ndarray
    explained_variance: np.ndarray
    selection: pd.DataFrame
    labels: dict[str, np.ndarray] = field(default_factory=dict)
    scores: pd.DataFrame | None = None
    dbscan_eps: float | None = None


def _scores(X: np.ndarray, labels: np.ndarray) -> dict:
    mask = labels != -1  # ignore DBSCAN noise when scoring
    n_clusters = len(set(labels[mask]))
    if n_clusters < 2:
        return {"clusters": n_clusters, "silhouette": np.nan, "davies_bouldin": np.nan, "calinski_harabasz": np.nan}
    return {
        "clusters": n_clusters,
        "noise_share": float(np.mean(~mask)),
        "silhouette": silhouette_score(X[mask], labels[mask]),
        "davies_bouldin": davies_bouldin_score(X[mask], labels[mask]),
        "calinski_harabasz": calinski_harabasz_score(X[mask], labels[mask]),
    }


def choose_eps(X: np.ndarray, min_samples: int, max_noise: float = 0.25) -> float:
    """Pick DBSCAN's eps from the k-nearest-neighbour distance distribution.

    The classic "knee" of the k-distance curve merges this data into a single
    dense blob, so candidate eps values are taken from the 5th–95th
    percentiles of the k-distances, and the one with the best silhouette is
    kept among those giving at least two clusters and at most ``max_noise``
    of points labelled noise.
    """
    distances = NearestNeighbors(n_neighbors=min_samples + 1).fit(X).kneighbors(X)[0][:, -1]
    best_eps, best_score = float(np.median(distances)), -1.0
    for eps in np.percentile(distances, np.arange(5, 96, 5)):
        labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X)
        mask = labels != -1
        if len(set(labels[mask])) < 2 or np.mean(~mask) > max_noise:
            continue
        score = silhouette_score(X[mask], labels[mask])
        if score > best_score:
            best_eps, best_score = float(eps), score
    return best_eps


def run(df: pd.DataFrame, k_range=range(2, 10), min_samples: int = 10, seed: int = 42) -> ClusteringResult:
    X = StandardScaler().fit_transform(select_features(df))
    pca = PCA(n_components=2, random_state=seed)
    Z = pca.fit_transform(X)

    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(Z)
        gm = GaussianMixture(n_components=k, random_state=seed).fit_predict(Z)
        rows.append(
            {
                "k": k,
                "kmeans_silhouette": silhouette_score(Z, km),
                "gmm_davies_bouldin": davies_bouldin_score(Z, gm),
            }
        )
    selection = pd.DataFrame(rows)
    k_km = int(selection.loc[selection["kmeans_silhouette"].idxmax(), "k"])
    k_gm = int(selection.loc[selection["gmm_davies_bouldin"].idxmin(), "k"])

    eps = choose_eps(Z, min_samples)
    labels = {
        f"k-means (k={k_km})": KMeans(n_clusters=k_km, n_init=10, random_state=seed).fit_predict(Z),
        f"GMM (k={k_gm})": GaussianMixture(n_components=k_gm, random_state=seed).fit_predict(Z),
        f"DBSCAN (eps={eps:.2f})": DBSCAN(eps=eps, min_samples=min_samples).fit_predict(Z),
    }
    scores = pd.DataFrame({name: _scores(Z, lab) for name, lab in labels.items()}).T
    return ClusteringResult(Z, pca.explained_variance_ratio_, selection, labels, scores, eps)


def profile(df: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """Mean of the key weather variables per cluster, to give the clusters meaning."""
    cols = [
        "Temperature (Mean)",
        "Relative Humidity (Mean)",
        "Sunshine Duration",
        "Precipitation Total",
        "Wind Speed (Mean)",
    ]
    out = df.assign(cluster=labels).groupby("cluster")[cols].mean().round(1)
    out.insert(0, "days", pd.Series(labels).value_counts().sort_index())
    return out
