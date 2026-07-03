#!/usr/bin/env python
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import seaborn as sns


H5AD = (
    "/Users/lujiang/Desktop/vs_projects/zebrafish-singlecell-portal/"
    "annotated_clustered_corrected_doubletRemoved_Zebrafishes.h5ad"
)
ROD_SCORES = (
    "results/tables/panel_d_rod_bimodality_diagnostics/"
    "rod_scores_with_metadata_fc0_pct005_no_other.csv"
)
TABLES_DIR = Path("results/tables/panel_d_rod_leiden_umap_diagnostics")
FIGURES_DIR = Path("results/figures/panel_d_rod_leiden_umap_diagnostics")


def add_cluster_labels(ax, data: pd.DataFrame, clusters: list[str], color: str = "black") -> None:
    for cluster in clusters:
        sub = data[data["leiden"].eq(cluster)]
        if sub.empty:
            continue
        x = sub["UMAP1"].median()
        y = sub["UMAP2"].median()
        ax.text(
            x,
            y,
            cluster,
            ha="center",
            va="center",
            fontsize=8,
            fontweight="bold",
            color=color,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=color, linewidth=0.7),
        )


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    adata = sc.read_h5ad(H5AD, backed="r")
    umap = np.asarray(adata.obsm["X_umap"])
    obs = adata.obs[["leiden", "celltype", "renamed_samples"]].copy()
    obs["leiden"] = obs["leiden"].astype(str)
    obs["cell_id"] = obs.index.astype(str)
    obs["UMAP1"] = umap[:, 0]
    obs["UMAP2"] = umap[:, 1]
    obs["is_rod"] = obs["celltype"].astype(str).eq("Rod")

    rod_scores = pd.read_csv(ROD_SCORES, usecols=["cell_id", "fidelity_score", "score_bin"])
    obs = obs.merge(rod_scores, on="cell_id", how="left")
    obs.to_csv(TABLES_DIR / "umap_metadata_with_rod_scores.csv", index=False)

    rod_clusters = ["30", "86", "78", "51", "22", "87", "19"]
    low_high_clusters = ["30", "51", "87"]
    rod = obs[obs["is_rod"]].copy()
    cluster_summary = (
        rod.groupby(["leiden", "renamed_samples"], observed=False)
        .agg(
            n_cells=("cell_id", "size"),
            median_score=("fidelity_score", "median"),
            low_fraction=("fidelity_score", lambda x: (x <= 0.30).mean()),
            high_fraction=("fidelity_score", lambda x: (x > 0.45).mean()),
            median_umap1=("UMAP1", "median"),
            median_umap2=("UMAP2", "median"),
        )
        .reset_index()
        .sort_values(["leiden", "renamed_samples"])
    )
    cluster_summary.to_csv(TABLES_DIR / "rod_umap_leiden_condition_summary.csv", index=False)

    sns.set_theme(style="white")

    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    ax.scatter(obs["UMAP1"], obs["UMAP2"], s=0.25, c="#d6d6d6", linewidths=0, rasterized=True)
    palette = sns.color_palette("tab10", n_colors=len(rod_clusters))
    colors = dict(zip(rod_clusters, palette))
    for cluster in rod_clusters:
        sub = rod[rod["leiden"].eq(cluster)]
        ax.scatter(
            sub["UMAP1"],
            sub["UMAP2"],
            s=1.2,
            color=colors[cluster],
            linewidths=0,
            label=f"Rod L{cluster}",
            rasterized=True,
        )
    add_cluster_labels(ax, rod, rod_clusters)
    ax.set_title("UMAP: Rod Leiden subclusters")
    ax.set_xlabel("UMAP1")
    ax.set_ylabel("UMAP2")
    ax.legend(markerscale=5, bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "umap_rod_leiden_subclusters.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    ax.scatter(obs["UMAP1"], obs["UMAP2"], s=0.25, c="#d6d6d6", linewidths=0, rasterized=True)
    score_palette = {
        "low<=0.30": "#d62728",
        "mid0.30-0.45": "#ffbf00",
        "high>0.45": "#1f77b4",
    }
    for score_bin, color in score_palette.items():
        sub = rod[rod["score_bin"].astype(str).eq(score_bin)]
        ax.scatter(
            sub["UMAP1"],
            sub["UMAP2"],
            s=1.2,
            color=color,
            linewidths=0,
            label=score_bin,
            rasterized=True,
        )
    add_cluster_labels(ax, rod, low_high_clusters)
    ax.set_title("UMAP: Rod fidelity score bins")
    ax.set_xlabel("UMAP1")
    ax.set_ylabel("UMAP2")
    ax.legend(markerscale=5, bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "umap_rod_score_bins.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    ax.scatter(obs["UMAP1"], obs["UMAP2"], s=0.25, c="#d6d6d6", linewidths=0, rasterized=True)
    condition_palette = {"LD": "#1f77b4", "NMDA": "#ff7f0e", "Control": "#2ca02c"}
    for condition in ["LD", "NMDA", "Control"]:
        sub = rod[rod["renamed_samples"].astype(str).eq(condition)]
        ax.scatter(
            sub["UMAP1"],
            sub["UMAP2"],
            s=1.0,
            color=condition_palette[condition],
            linewidths=0,
            label=f"Rod {condition}",
            alpha=0.75,
            rasterized=True,
        )
    add_cluster_labels(ax, rod, low_high_clusters)
    ax.set_title("UMAP: Rod cells by condition")
    ax.set_xlabel("UMAP1")
    ax.set_ylabel("UMAP2")
    ax.legend(markerscale=5, bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "umap_rod_condition.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    ax.scatter(obs["UMAP1"], obs["UMAP2"], s=0.25, c="#d6d6d6", linewidths=0, rasterized=True)
    sub = rod.dropna(subset=["fidelity_score"])
    sca = ax.scatter(
        sub["UMAP1"],
        sub["UMAP2"],
        s=1.2,
        c=sub["fidelity_score"],
        cmap="viridis",
        vmin=0.0,
        vmax=0.75,
        linewidths=0,
        rasterized=True,
    )
    add_cluster_labels(ax, rod, low_high_clusters, color="black")
    fig.colorbar(sca, ax=ax, label="Rod Pearson fidelity")
    ax.set_title("UMAP: Rod Pearson fidelity")
    ax.set_xlabel("UMAP1")
    ax.set_ylabel("UMAP2")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "umap_rod_pearson_fidelity.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(TABLES_DIR.resolve())
    print(FIGURES_DIR.resolve())
    print((FIGURES_DIR / "umap_rod_leiden_subclusters.png").resolve())
    print((FIGURES_DIR / "umap_rod_score_bins.png").resolve())


if __name__ == "__main__":
    main()
