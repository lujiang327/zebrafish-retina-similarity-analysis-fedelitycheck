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
SCORES = (
    "results/tables/panel_d_broad_gene_set_pearson/"
    "panel_d_pearson_scores_fc0_pct0.05_no_other_padj0.05.csv"
)
TABLES_DIR = Path("results/tables/panel_d_rod_bimodality_diagnostics")
FIGURES_DIR = Path("results/figures/panel_d_rod_bimodality_diagnostics")


def summarize_by(rod: pd.DataFrame, column: str) -> pd.DataFrame:
    return (
        rod.groupby(column, observed=False)
        .agg(
            n_cells=("fidelity_score", "size"),
            mean_score=("fidelity_score", "mean"),
            median_score=("fidelity_score", "median"),
            q25=("fidelity_score", lambda x: x.quantile(0.25)),
            q75=("fidelity_score", lambda x: x.quantile(0.75)),
            low_fraction=("fidelity_score", lambda x: (x <= 0.30).mean()),
            high_fraction=("fidelity_score", lambda x: (x > 0.45).mean()),
            median_detected_n_genes=("detected_n_genes", "median"),
            median_total_counts=("total_counts", "median"),
            median_pct_counts_mt=("pct_counts_mt", "median"),
        )
        .reset_index()
        .sort_values(["median_score", "n_cells"], ascending=[True, False])
    )


def write_bin_summary(rod: pd.DataFrame, column: str) -> None:
    summary = (
        rod.groupby([column, "score_bin"], observed=False)
        .size()
        .rename("n_cells")
        .reset_index()
    )
    totals = rod.groupby(column, observed=False).size().rename("total_cells").reset_index()
    summary = summary.merge(totals, on=column)
    summary["fraction"] = summary["n_cells"] / summary["total_cells"]
    summary.to_csv(TABLES_DIR / f"rod_score_bins_by_{column}.csv", index=False)


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    scores = pd.read_csv(SCORES)
    rod = scores[scores["cell_type"].eq("Rod")].copy()

    adata = sc.read_h5ad(H5AD, backed="r")
    obs_columns = [
        "sample",
        "renamed_samples",
        "leiden",
        "celltype",
        "n_genes",
        "total_counts",
        "pct_counts_mt",
    ]
    obs = adata.obs[obs_columns].copy()
    obs = obs.rename(columns={"n_genes": "detected_n_genes"})
    obs["leiden"] = obs["leiden"].astype(str)
    rod = rod.join(obs, on="cell_id")
    rod["score_bin"] = pd.cut(
        rod["fidelity_score"],
        bins=[-np.inf, 0.30, 0.45, np.inf],
        labels=["low<=0.30", "mid0.30-0.45", "high>0.45"],
    )

    rod.to_csv(TABLES_DIR / "rod_scores_with_metadata_fc0_pct005_no_other.csv", index=False)
    for column in ["condition", "sample", "renamed_samples", "leiden"]:
        summarize_by(rod, column).to_csv(TABLES_DIR / f"rod_score_summary_by_{column}.csv", index=False)
        write_bin_summary(rod, column)

    condition_leiden = (
        rod.groupby(["condition", "leiden"], observed=False)
        .agg(
            n_cells=("fidelity_score", "size"),
            median_score=("fidelity_score", "median"),
            mean_score=("fidelity_score", "mean"),
            low_fraction=("fidelity_score", lambda x: (x <= 0.30).mean()),
            high_fraction=("fidelity_score", lambda x: (x > 0.45).mean()),
        )
        .reset_index()
    )
    condition_leiden = condition_leiden[condition_leiden["n_cells"] >= 10].sort_values(
        ["condition", "median_score"]
    )
    condition_leiden.to_csv(
        TABLES_DIR / "rod_score_summary_by_condition_leiden_min10.csv",
        index=False,
    )

    sns.set_theme(style="whitegrid")

    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    sns.histplot(
        data=rod,
        x="fidelity_score",
        hue="condition",
        bins=40,
        element="step",
        stat="density",
        common_norm=False,
        ax=ax,
    )
    ax.axvline(0.30, color="0.25", linestyle="--", linewidth=0.8)
    ax.axvline(0.45, color="0.25", linestyle="--", linewidth=0.8)
    ax.set_title("Rod Pearson score density")
    ax.set_xlabel("Pearson similarity to Control centroid")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "rod_score_density_by_condition.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    sample_order = rod.groupby("sample", observed=False)["fidelity_score"].median().dropna().sort_values().index
    fig, ax = plt.subplots(figsize=(max(7.0, len(sample_order) * 0.7), 4.8))
    sns.violinplot(
        data=rod,
        x="sample",
        y="fidelity_score",
        hue="condition",
        order=sample_order,
        cut=0,
        inner="quartile",
        ax=ax,
    )
    ax.set_title("Rod Pearson scores by sample")
    ax.set_xlabel("")
    ax.set_ylabel("Pearson similarity to Control centroid")
    ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "rod_scores_by_sample.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    major_leiden = rod["leiden"].value_counts()
    major_leiden = major_leiden[major_leiden >= 25].index
    plot_rod = rod[rod["leiden"].isin(major_leiden)].copy()
    leiden_order = (
        plot_rod.groupby("leiden", observed=False)["fidelity_score"].median().sort_values().index
    )
    fig, ax = plt.subplots(figsize=(max(8.0, len(leiden_order) * 0.45), 5.0))
    sns.boxplot(
        data=plot_rod,
        x="leiden",
        y="fidelity_score",
        hue="condition",
        order=leiden_order,
        showfliers=False,
        ax=ax,
    )
    ax.set_title("Rod Pearson scores by Leiden cluster (n >= 25 Rod cells)")
    ax.set_xlabel("Leiden")
    ax.set_ylabel("Pearson similarity to Control centroid")
    ax.tick_params(axis="x", rotation=90)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "rod_scores_by_leiden_boxplot.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(TABLES_DIR.resolve())
    print(FIGURES_DIR.resolve())
    print((TABLES_DIR / "rod_score_summary_by_sample.csv").resolve())
    print((TABLES_DIR / "rod_score_summary_by_condition_leiden_min10.csv").resolve())


if __name__ == "__main__":
    main()
