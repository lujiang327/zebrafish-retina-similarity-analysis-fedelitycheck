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
from scipy import sparse


H5AD = (
    "/Users/lujiang/Desktop/vs_projects/zebrafish-singlecell-portal/"
    "annotated_clustered_corrected_doubletRemoved_Zebrafishes.h5ad"
)
KNOWN_SCORES = (
    "results/tables/panel_e_offtarget_known_mg_mgpc/"
    "panel_e_top50_mg_mgpc_offtarget_scores.csv"
)
FIDELITY_SCORES = (
    "results/tables/panel_d_broad_gene_set_pearson_with_control/"
    "panel_d_pearson_scores_fc0_pct0.05_no_other_padj0.05.csv"
)
TABLES_DIR = Path("results/tables/panel_e_rod_known_mg_mgpc_diagnostics")
FIGURES_DIR = Path("results/figures/panel_e_rod_known_mg_mgpc_diagnostics")

ROD_MARKERS = [
    "rho",
    "gnat1",
    "pde6b",
    "pde6a",
    "pde6ga",
    "guca1b",
    "guca1a",
    "sagb",
    "rcvrna",
    "cnga1a",
    "cnga1b",
    "cngb1a",
    "cngb1b",
    "rhol",
    "grk1a",
    "slc24a1",
]
MG_MARKERS = [
    "glula",
    "rlbp1a",
    "apoeb",
    "atp1a1b",
    "slc1a2b",
    "slc1a3a",
    "vim",
    "gfap",
    "sox2",
    "sox9b",
    "her4.1",
    "ascl1a",
    "lin28a",
    "stat3",
    "mki67",
    "pcna",
]


def dense(matrix):
    if sparse.issparse(matrix):
        return matrix.toarray()
    return np.asarray(matrix)


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    known = pd.read_csv(KNOWN_SCORES)
    rod = known[known["cell_type"].eq("Rod")].copy()
    fidelity = pd.read_csv(FIDELITY_SCORES)
    fidelity = fidelity[fidelity["cell_type"].eq("Rod")][["cell_id", "fidelity_score"]].rename(
        columns={"fidelity_score": "broad_rod_fidelity"}
    )
    rod = rod.merge(fidelity, on="cell_id", how="left")

    adata = sc.read_h5ad(H5AD, backed="r")
    obs = adata.obs[
        [
            "sample",
            "renamed_samples",
            "leiden",
            "celltype",
            "n_genes",
            "total_counts",
            "pct_counts_mt",
        ]
    ].copy()
    obs["leiden"] = obs["leiden"].astype(str)
    obs = obs.rename(columns={"n_genes": "detected_n_genes"})
    rod = rod.join(obs, on="cell_id")

    q75 = rod["offtarget_module_score"].quantile(0.75)
    q25 = rod["offtarget_module_score"].quantile(0.25)
    rod["known_mg_mgpc_score_bin"] = pd.cut(
        rod["offtarget_module_score"],
        bins=[-np.inf, q25, q75, np.inf],
        labels=[f"low<=Q25({q25:.3f})", "mid", f"high>Q75({q75:.3f})"],
    )

    var_names = adata.raw.var_names if adata.raw is not None else adata.var_names
    x = adata.raw.X if adata.raw is not None else adata.X
    lookup = {gene: i for i, gene in enumerate(var_names.astype(str))}
    used_rod_markers = [gene for gene in ROD_MARKERS if gene in lookup]
    used_mg_markers = [gene for gene in MG_MARKERS if gene in lookup]
    all_genes = used_rod_markers + used_mg_markers
    gene_idx = [lookup[gene] for gene in all_genes]
    cell_idx = adata.obs_names.get_indexer(rod["cell_id"])
    expr = dense(x[cell_idx][:, gene_idx])
    expr_df = pd.DataFrame(expr, columns=all_genes, index=rod.index)
    rod["canonical_rod_marker_mean"] = expr_df[used_rod_markers].mean(axis=1)
    rod["canonical_rod_marker_frac_expr"] = (expr_df[used_rod_markers] > 0).mean(axis=1)
    rod["known_mg_mgpc_marker_mean"] = expr_df[used_mg_markers].mean(axis=1)
    rod["known_mg_mgpc_marker_frac_expr"] = (expr_df[used_mg_markers] > 0).mean(axis=1)

    rod.to_csv(TABLES_DIR / "rod_known_mg_mgpc_scores_with_metadata_and_markers.csv", index=False)
    pd.DataFrame({"gene": used_rod_markers, "marker_set": "canonical_rod"}).to_csv(
        TABLES_DIR / "canonical_rod_markers_used.csv",
        index=False,
    )
    pd.DataFrame({"gene": used_mg_markers, "marker_set": "known_mg_mgpc"}).to_csv(
        TABLES_DIR / "known_mg_mgpc_markers_used_for_diagnostic.csv",
        index=False,
    )

    by_bin = (
        rod.groupby(["condition", "known_mg_mgpc_score_bin"], observed=False)
        .agg(
            n_cells=("cell_id", "size"),
            median_known_mg_mgpc_score=("offtarget_module_score", "median"),
            median_broad_rod_fidelity=("broad_rod_fidelity", "median"),
            median_rod_marker_mean=("canonical_rod_marker_mean", "median"),
            median_rod_marker_frac_expr=("canonical_rod_marker_frac_expr", "median"),
            median_mg_marker_mean=("known_mg_mgpc_marker_mean", "median"),
            median_mg_marker_frac_expr=("known_mg_mgpc_marker_frac_expr", "median"),
            median_detected_n_genes=("detected_n_genes", "median"),
            median_total_counts=("total_counts", "median"),
            median_pct_counts_mt=("pct_counts_mt", "median"),
        )
        .reset_index()
    )
    by_bin.to_csv(TABLES_DIR / "rod_known_mg_mgpc_score_bin_summary.csv", index=False)

    by_leiden = (
        rod.groupby(["condition", "leiden"], observed=False)
        .agg(
            n_cells=("cell_id", "size"),
            median_known_mg_mgpc_score=("offtarget_module_score", "median"),
            median_broad_rod_fidelity=("broad_rod_fidelity", "median"),
            median_rod_marker_mean=("canonical_rod_marker_mean", "median"),
            median_mg_marker_mean=("known_mg_mgpc_marker_mean", "median"),
            high_score_fraction=("offtarget_module_score", lambda x: (x > q75).mean()),
        )
        .reset_index()
    )
    by_leiden = by_leiden[by_leiden["n_cells"] >= 10].sort_values(
        ["condition", "median_known_mg_mgpc_score"],
        ascending=[True, False],
    )
    by_leiden.to_csv(TABLES_DIR / "rod_known_mg_mgpc_summary_by_condition_leiden_min10.csv", index=False)

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2))
    sns.scatterplot(
        data=rod,
        x="broad_rod_fidelity",
        y="offtarget_module_score",
        hue="condition",
        s=8,
        linewidth=0,
        alpha=0.55,
        ax=axes[0],
    )
    axes[0].set_xlabel("Broad Rod fidelity")
    axes[0].set_ylabel("Known MG/MGPC score")
    axes[0].set_title("Rod fidelity vs MG/MGPC score")

    sns.scatterplot(
        data=rod,
        x="canonical_rod_marker_mean",
        y="known_mg_mgpc_marker_mean",
        hue="condition",
        s=8,
        linewidth=0,
        alpha=0.55,
        legend=False,
        ax=axes[1],
    )
    axes[1].set_xlabel("Canonical Rod marker mean")
    axes[1].set_ylabel("Known MG/MGPC marker mean")
    axes[1].set_title("Rod vs MG/MGPC marker expression")

    major = rod["leiden"].value_counts()
    major = major[major >= 25].index
    plot_rod = rod[rod["leiden"].isin(major)].copy()
    order = (
        plot_rod.groupby("leiden", observed=False)["offtarget_module_score"].median().sort_values().index
    )
    sns.boxplot(
        data=plot_rod,
        x="leiden",
        y="offtarget_module_score",
        hue="condition",
        order=order,
        showfliers=False,
        ax=axes[2],
    )
    axes[2].tick_params(axis="x", rotation=90)
    axes[2].set_xlabel("Leiden")
    axes[2].set_ylabel("Known MG/MGPC score")
    axes[2].set_title("Rod MG/MGPC score by cluster")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "rod_known_mg_mgpc_diagnostic_panels.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(TABLES_DIR.resolve())
    print(FIGURES_DIR.resolve())
    print((TABLES_DIR / "rod_known_mg_mgpc_score_bin_summary.csv").resolve())
    print((TABLES_DIR / "rod_known_mg_mgpc_summary_by_condition_leiden_min10.csv").resolve())


if __name__ == "__main__":
    main()
