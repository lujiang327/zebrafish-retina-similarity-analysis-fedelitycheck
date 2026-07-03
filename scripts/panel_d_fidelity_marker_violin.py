#!/usr/bin/env python
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import anndata as ad
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import seaborn as sns
from scipy import sparse
from scipy.stats import rankdata

from fidelity_utils import (
    finite_similarity,
    get_expression_source,
    load_config,
    mean_expression_by_mask,
    normalize_labels,
    resolve_metadata_columns,
    setup_logging,
)


LOGGER = logging.getLogger("retina_fidelity")

DEFAULT_H5AD = (
    "/Users/lujiang/Desktop/vs_projects/zebrafish-singlecell-portal/"
    "annotated_clustered_corrected_doubletRemoved_Zebrafishes.h5ad"
)
DEFAULT_CELL_TYPES = ["Rod", "Cones", "BC", "AC", "HC", "RGC"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Panel D: score LD and NMDA cells against same-cell-type Control "
            "centroids using Control-enriched marker gene sets."
        )
    )
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--h5ad", default=DEFAULT_H5AD)
    parser.add_argument("--tables-dir", default="results/tables/panel_d_fidelity_marker_violin")
    parser.add_argument("--figures-dir", default="results/figures/panel_d_fidelity_marker_violin")
    parser.add_argument("--cell-types", nargs="+", default=DEFAULT_CELL_TYPES)
    parser.add_argument("--plot-conditions", nargs="+", default=["LD", "NMDA"])
    parser.add_argument("--control-label", default=None)
    parser.add_argument("--condition-key", default=None)
    parser.add_argument("--cell-type-key", default=None)
    parser.add_argument("--metric", choices=["pearson", "spearman", "cosine"], default="pearson")
    parser.add_argument("--rank-method", default="wilcoxon")
    parser.add_argument("--min-avg-log2fc", type=float, default=0.5)
    parser.add_argument("--min-pct-target", type=float, default=0.25)
    parser.add_argument("--max-pct-other", type=float, default=0.25)
    parser.add_argument("--max-p-adj", type=float, default=0.05)
    parser.add_argument("--min-genes", type=int, default=10)
    parser.add_argument("--max-genes", type=int, default=300)
    parser.add_argument("--figure-format", default="png")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def sort_key(value: str):
    return int(value) if str(value).isdigit() else str(value)


def dense_matrix(matrix) -> np.ndarray:
    if sparse.issparse(matrix):
        return matrix.toarray()
    return np.asarray(matrix)


def score_matrix_to_centroid(matrix, centroid: np.ndarray, metric: str) -> np.ndarray:
    x = dense_matrix(matrix).astype(float, copy=False)
    y = np.asarray(centroid, dtype=float)
    valid = np.isfinite(y)
    x = x[:, valid]
    y = y[valid]
    if y.size < 2 or np.allclose(y, y[0]):
        return np.full(x.shape[0], np.nan)

    if metric == "cosine":
        y_norm = np.linalg.norm(y)
        x_norm = np.linalg.norm(x, axis=1)
        denom = x_norm * y_norm
        scores = np.full(x.shape[0], np.nan)
        nonzero = denom > 0
        scores[nonzero] = (x[nonzero] @ y) / denom[nonzero]
        return scores

    if metric == "pearson":
        y_centered = y - y.mean()
        y_norm = np.linalg.norm(y_centered)
        x_centered = x - x.mean(axis=1, keepdims=True)
        x_norm = np.linalg.norm(x_centered, axis=1)
        denom = x_norm * y_norm
        scores = np.full(x.shape[0], np.nan)
        nonzero = denom > 0
        scores[nonzero] = (x_centered[nonzero] @ y_centered) / denom[nonzero]
        return scores

    if metric == "spearman":
        y_rank = rankdata(y)
        scores = np.empty(x.shape[0], dtype=float)
        for i in range(x.shape[0]):
            scores[i] = finite_similarity(rankdata(x[i, :]), y_rank, "pearson")
        return scores

    raise ValueError(f"Unsupported metric: {metric}")


def fraction_expressed(matrix) -> np.ndarray:
    if sparse.issparse(matrix):
        return np.asarray((matrix > 0).mean(axis=0)).ravel()
    return (np.asarray(matrix) > 0).mean(axis=0)


def build_control_marker_table(
    expression,
    var_names: np.ndarray,
    obs: pd.DataFrame,
    control_mask: np.ndarray,
    cell_types: list[str],
    rank_method: str,
) -> pd.DataFrame:
    control_indices = np.where(control_mask & obs["_cell_type"].isin(cell_types).to_numpy())[0]
    if control_indices.size == 0:
        raise ValueError("No Control cells found for the requested Panel D cell types.")

    control_expr = expression[control_indices]
    marker_adata = ad.AnnData(X=control_expr)
    marker_adata.var_names = pd.Index(var_names.astype(str))
    marker_adata.obs["_cell_type"] = obs.iloc[control_indices]["_cell_type"].to_numpy()

    sc.tl.rank_genes_groups(
        marker_adata,
        groupby="_cell_type",
        groups=cell_types,
        reference="rest",
        method=rank_method,
        use_raw=False,
        pts=True,
        key_added="panel_d_control_markers",
    )

    result = marker_adata.uns["panel_d_control_markers"]
    rows = []
    names = pd.DataFrame(result["names"])
    logfc = pd.DataFrame(result["logfoldchanges"])
    pvals_adj = pd.DataFrame(result["pvals_adj"])
    pts = result.get("pts")
    pts_rest = result.get("pts_rest")

    for cell_type in names.columns:
        for rank, gene in enumerate(names[cell_type].astype(str)):
            row = {
                "cell_type": cell_type,
                "rank": rank + 1,
                "gene": gene,
                "avg_log2FC": float(logfc.loc[rank, cell_type]),
                "p_adj": float(pvals_adj.loc[rank, cell_type]),
            }
            if pts is not None:
                row["pct_in_target"] = float(pts.loc[gene, cell_type])
            if pts_rest is not None:
                row["pct_in_other"] = float(pts_rest.loc[gene, cell_type])
            rows.append(row)

    return pd.DataFrame(rows)


def filter_markers(
    markers: pd.DataFrame,
    min_avg_log2fc: float,
    min_pct_target: float,
    max_pct_other: float,
    max_p_adj: float,
    min_genes: int,
    max_genes: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    selected_frames = []
    summary_rows = []
    for cell_type, group in markers.groupby("cell_type", sort=False):
        filtered = group[
            (group["avg_log2FC"] >= min_avg_log2fc)
            & (group["pct_in_target"] >= min_pct_target)
            & (group["pct_in_other"] <= max_pct_other)
            & (group["p_adj"] <= max_p_adj)
        ].copy()
        filtered = filtered.sort_values(
            ["avg_log2FC", "pct_in_target", "pct_in_other"],
            ascending=[False, False, True],
        ).head(max_genes)
        selected_frames.append(filtered)
        summary_rows.append(
            {
                "cell_type": cell_type,
                "n_selected_markers": int(filtered.shape[0]),
                "min_genes_required": int(min_genes),
                "passes_min_genes": bool(filtered.shape[0] >= min_genes),
                "selected_genes": ";".join(filtered["gene"].astype(str)),
            }
        )
    selected = pd.concat(selected_frames, ignore_index=True) if selected_frames else pd.DataFrame()
    return selected, pd.DataFrame(summary_rows)


def score_cells(
    expression,
    var_names: np.ndarray,
    obs: pd.DataFrame,
    selected_markers: pd.DataFrame,
    cell_types: list[str],
    control_label: str,
    plot_conditions: list[str],
    metric: str,
    expression_source: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    lookup = {str(gene): idx for idx, gene in enumerate(var_names.astype(str))}
    records = []
    skipped = []
    for cell_type in cell_types:
        marker_genes = selected_markers.loc[
            selected_markers["cell_type"] == cell_type,
            "gene",
        ].astype(str).tolist()
        gene_idx = np.array([lookup[gene] for gene in marker_genes if gene in lookup], dtype=int)
        if gene_idx.size < 2:
            skipped.append(
                {
                    "cell_type": cell_type,
                    "reason": "fewer than 2 selected markers",
                    "n_markers": int(gene_idx.size),
                }
            )
            continue

        cell_type_mask = (obs["_cell_type"] == cell_type).to_numpy()
        reference_mask = cell_type_mask & (obs["_condition"] == control_label).to_numpy()
        if reference_mask.sum() < 2:
            skipped.append(
                {
                    "cell_type": cell_type,
                    "reason": "fewer than 2 Control reference cells",
                    "n_markers": int(gene_idx.size),
                }
            )
            continue

        centroid = mean_expression_by_mask(expression[:, gene_idx], reference_mask)
        score_mask = cell_type_mask & obs["_condition"].isin(plot_conditions).to_numpy()
        score_indices = np.where(score_mask)[0]
        if score_indices.size == 0:
            skipped.append(
                {
                    "cell_type": cell_type,
                    "reason": "no cells in plot conditions",
                    "n_markers": int(gene_idx.size),
                }
            )
            continue

        scores = score_matrix_to_centroid(
            expression[score_indices][:, gene_idx],
            centroid,
            metric,
        )
        for index, score in zip(score_indices, scores):
            records.append(
                {
                    "cell_id": obs.index[index],
                    "cell_type": cell_type,
                    "condition": obs.iloc[index]["_condition"],
                    "metric": metric,
                    "gene_set": "control_enriched_markers",
                    "n_genes": int(gene_idx.size),
                    "fidelity_score": float(score) if np.isfinite(score) else np.nan,
                    "reference_condition": control_label,
                    "reference_n_cells": int(reference_mask.sum()),
                    "expression_source": expression_source,
                }
            )
    return pd.DataFrame(records), pd.DataFrame(skipped)


def summarize_scores(scores: pd.DataFrame) -> pd.DataFrame:
    if scores.empty:
        return pd.DataFrame()
    return (
        scores.groupby(["cell_type", "condition", "metric", "gene_set"], observed=False)
        .agg(
            n_cells=("fidelity_score", "size"),
            mean_fidelity=("fidelity_score", "mean"),
            median_fidelity=("fidelity_score", "median"),
            std_fidelity=("fidelity_score", "std"),
            n_genes=("n_genes", "first"),
            reference_n_cells=("reference_n_cells", "first"),
        )
        .reset_index()
    )


def plot_panel_d(
    scores: pd.DataFrame,
    cell_types: list[str],
    plot_conditions: list[str],
    metric: str,
    figures_dir: Path,
    dpi: int,
    fmt: str,
) -> None:
    if scores.empty:
        return
    plot_data = scores.copy()
    plot_data["cell_type"] = pd.Categorical(plot_data["cell_type"], categories=cell_types, ordered=True)
    plot_data["condition"] = pd.Categorical(
        plot_data["condition"],
        categories=plot_conditions,
        ordered=True,
    )
    plot_data = plot_data.sort_values(["cell_type", "condition"])

    fig_width = max(8.0, 1.25 * len(cell_types) + 2.5)
    fig, ax = plt.subplots(figsize=(fig_width, 5.0))
    sns.violinplot(
        data=plot_data,
        x="cell_type",
        y="fidelity_score",
        hue="condition",
        order=cell_types,
        hue_order=plot_conditions,
        cut=0,
        inner="quartile",
        linewidth=0.7,
        ax=ax,
    )
    ax.set_xlabel("")
    ax.set_ylabel(f"{metric.title()} similarity to Control marker centroid")
    ax.set_title("Panel D: LD vs NMDA fidelity to Control cell-type markers")
    ax.tick_params(axis="x", labelrotation=35)
    ax.legend(title="Condition", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(figures_dir / f"panel_d_fidelity_violin_{metric}.{fmt}", dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    grid = sns.catplot(
        data=plot_data,
        x="condition",
        y="fidelity_score",
        col="cell_type",
        col_order=cell_types,
        kind="violin",
        cut=0,
        inner="quartile",
        sharey=True,
        height=2.7,
        aspect=0.9,
    )
    grid.set_axis_labels("", f"{metric.title()} similarity")
    grid.set_titles("{col_name}")
    for ax in grid.axes.flat:
        ax.tick_params(axis="x", labelrotation=35)
    grid.fig.suptitle("Panel D: LD vs NMDA fidelity by cell type", y=1.05)
    grid.fig.savefig(
        figures_dir / f"panel_d_fidelity_violin_facets_{metric}.{fmt}",
        dpi=dpi,
        bbox_inches="tight",
    )
    plt.close(grid.fig)


def main() -> None:
    args = parse_args()
    setup_logging(args.verbose)

    tables_dir = Path(args.tables_dir)
    figures_dir = Path(args.figures_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    config = load_config(args.config)
    adata = sc.read_h5ad(args.h5ad)
    condition_column, cell_type_column = resolve_metadata_columns(adata, config)
    if args.condition_key:
        condition_column = args.condition_key
    if args.cell_type_key:
        cell_type_column = args.cell_type_key

    expression, var_names, expression_source = get_expression_source(adata, config)
    obs = adata.obs.copy()
    obs["_condition"] = normalize_labels(obs[condition_column])
    obs["_cell_type"] = normalize_labels(obs[cell_type_column])

    control_label = args.control_label or config.get("metadata", {}).get("control_label", "Control")
    cell_types = [ct for ct in args.cell_types if ct in set(obs["_cell_type"])]
    missing_cell_types = [ct for ct in args.cell_types if ct not in set(obs["_cell_type"])]
    if missing_cell_types:
        LOGGER.warning("Requested cell types not found and will be skipped: %s", missing_cell_types)
    if not cell_types:
        raise ValueError("None of the requested cell types were found in the h5ad.")

    run_params = pd.DataFrame(
        [
            {
                "input_h5ad": args.h5ad,
                "condition_column": condition_column,
                "cell_type_column": cell_type_column,
                "control_label": control_label,
                "plot_conditions": ";".join(args.plot_conditions),
                "cell_types": ";".join(cell_types),
                "expression_source": expression_source,
                "metric": args.metric,
                "rank_method": args.rank_method,
                "min_avg_log2FC": args.min_avg_log2fc,
                "min_pct_target": args.min_pct_target,
                "max_pct_other": args.max_pct_other,
                "max_p_adj": args.max_p_adj,
                "min_genes": args.min_genes,
                "max_genes": args.max_genes,
            }
        ]
    )
    run_params.to_csv(tables_dir / "panel_d_run_parameters.csv", index=False)

    control_mask = (obs["_condition"] == control_label).to_numpy()
    LOGGER.info("Finding Control-enriched markers with %s cells.", int(control_mask.sum()))
    all_markers = build_control_marker_table(
        expression=expression,
        var_names=var_names,
        obs=obs,
        control_mask=control_mask,
        cell_types=cell_types,
        rank_method=args.rank_method,
    )
    all_markers.to_csv(tables_dir / "panel_d_control_marker_rankings_all.csv", index=False)

    selected_markers, marker_summary = filter_markers(
        all_markers,
        min_avg_log2fc=args.min_avg_log2fc,
        min_pct_target=args.min_pct_target,
        max_pct_other=args.max_pct_other,
        max_p_adj=args.max_p_adj,
        min_genes=args.min_genes,
        max_genes=args.max_genes,
    )
    selected_markers.to_csv(tables_dir / "panel_d_control_marker_genes_selected.csv", index=False)
    marker_summary.to_csv(tables_dir / "panel_d_control_marker_gene_summary.csv", index=False)

    LOGGER.info("Scoring LD/NMDA cells against Control marker centroids.")
    scores, skipped = score_cells(
        expression=expression,
        var_names=var_names,
        obs=obs,
        selected_markers=selected_markers,
        cell_types=cell_types,
        control_label=control_label,
        plot_conditions=args.plot_conditions,
        metric=args.metric,
        expression_source=expression_source,
    )
    scores.to_csv(tables_dir / "panel_d_fidelity_scores.csv", index=False)
    summarize_scores(scores).to_csv(tables_dir / "panel_d_fidelity_summary.csv", index=False)
    skipped.to_csv(tables_dir / "panel_d_skipped_cell_types.csv", index=False)

    plot_panel_d(
        scores=scores,
        cell_types=cell_types,
        plot_conditions=args.plot_conditions,
        metric=args.metric,
        figures_dir=figures_dir,
        dpi=args.dpi,
        fmt=args.figure_format,
    )

    print(tables_dir)
    print(figures_dir)
    print((tables_dir / "panel_d_fidelity_summary.csv").resolve())
    print((figures_dir / f"panel_d_fidelity_violin_{args.metric}.{args.figure_format}").resolve())


if __name__ == "__main__":
    main()
