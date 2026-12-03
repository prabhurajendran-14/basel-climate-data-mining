"""Run both analyses and write tables and figures to ``results/``.

Usage::

    python -m datamining.report data/
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from datamining import classification, clustering  # noqa: E402

RESULTS = Path(__file__).resolve().parents[2] / "results"


def plot_clusters(result: clustering.ClusteringResult, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharex=True, sharey=True)
    Z = result.embedding
    for ax, (name, labels) in zip(axes, result.labels.items(), strict=True):
        noise = labels == -1
        ax.scatter(Z[noise, 0], Z[noise, 1], s=6, c="#cbd5e1", label="noise" if noise.any() else None)
        ax.scatter(Z[~noise, 0], Z[~noise, 1], s=6, c=labels[~noise], cmap="tab10")
        ax.set_title(name, loc="left")
        ax.set_xlabel(f"PC1 ({result.explained_variance[0]:.0%} of variance)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel(f"PC2 ({result.explained_variance[1]:.0%})")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_selection(selection, path: Path) -> None:
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(
        selection["k"],
        selection["kmeans_silhouette"],
        "o-",
        color="#2563eb",
        label="k-means silhouette (higher is better)",
    )
    ax2 = ax1.twinx()
    ax2.plot(
        selection["k"],
        selection["gmm_davies_bouldin"],
        "s--",
        color="#ea580c",
        label="GMM Davies–Bouldin (lower is better)",
    )
    ax1.set_xlabel("number of clusters")
    ax1.set_ylabel("silhouette", color="#2563eb")
    ax2.set_ylabel("Davies–Bouldin", color="#ea580c")
    fig.legend(loc="upper right", frameon=False, fontsize=8)
    ax1.set_title("Choosing the number of clusters", loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(data_dir: str = "data") -> None:
    data = Path(data_dir)
    (RESULTS / "figures").mkdir(parents=True, exist_ok=True)

    climate = clustering.load_climate(data / "ClimateDataBasel.csv")
    result = clustering.run(climate)
    result.selection.round(4).to_csv(RESULTS / "cluster_selection.csv", index=False)
    result.scores.round(4).to_csv(RESULTS / "clustering_scores.csv")
    kmeans_name = next(n for n in result.labels if n.startswith("k-means"))
    profile = clustering.profile(climate, result.labels[kmeans_name])
    profile.to_csv(RESULTS / "kmeans_cluster_profile.csv")
    plot_clusters(result, RESULTS / "figures" / "clusters.png")
    plot_selection(result.selection, RESULTS / "figures" / "cluster_selection.png")

    X, y = classification.load_objects(data / "WLA.csv", data / "Labels.csv")
    cls = classification.evaluate(X, y)
    cls.to_csv(RESULTS / "classification_cv.csv")

    summary = {
        "pca_explained_variance": result.explained_variance.round(3).tolist(),
        "dbscan_eps": round(result.dbscan_eps, 3),
        "clustering": result.scores.round(3).to_dict(orient="index"),
        "classification": cls.to_dict(orient="index"),
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    print(result.selection.round(3).to_string(index=False))
    print(result.scores.round(3).to_string())
    print(profile.to_string())
    print(cls.to_string())


if __name__ == "__main__":
    main(*sys.argv[1:])
