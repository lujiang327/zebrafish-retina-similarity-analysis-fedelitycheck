#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse

from fidelity_utils import load_config, normalize_labels, resolve_metadata_columns, setup_logging
from panel_d_fidelity_marker_violin import DEFAULT_H5AD


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Volcano plot for Rod Control vs injured pooled LD+NMDA, excluding Rod Leiden clusters."
    )
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--h5ad", default=DEFAULT_H5AD)
    parser.add_argument("--tables-dir", default="results/tables/panel_e_rod_injured_volcano_exclude_leiden30_86")
    parser.add_argument("--figures-dir", default="results/figures/panel_e_rod_injured_volcano_exclude_leiden30_86")
    parser.add_argument("--condition-key", default=None)
    parser.add_argument("--cell-type-key", default=None)
    parser.add_argument("--leiden-key", default="leiden")
    parser.add_argument("--cell-type", default="Rod")
    parser.add_argument("--control-label", default="Control")
    parser.add_argument("--injured-labels", nargs="+", default=["LD", "NMDA"])
    parser.add_argument("--exclude-leiden", nargs="+", default=["30", "86"])
    parser.add_argument("--disable-leiden-exclusion", action="store_true")
    parser.add_argument("--rank-method", default="wilcoxon")
    parser.add_argument("--padj-threshold", type=float, default=0.05)
    parser.add_argument("--logfc-threshold", type=float, default=0.5)
    parser.add_argument("--label-top-n", type=int, default=20)
    parser.add_argument("--readable-x-limit", type=float, default=6.0)
    parser.add_argument("--readable-y-limit", type=float, default=80.0)
    parser.add_argument("--min-label-pct", type=float, default=0.05)
    parser.add_argument(
        "--min-pct-any-group",
        type=float,
        default=0.25,
        help="Keep genes detected in at least this fraction of Control or injured Rod cells for filtered volcano outputs.",
    )
    parser.add_argument("--figure-format", default="png")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def safe_label(value: str) -> str:
    return (
        str(value)
        .strip()
        .lower()
        .replace(" ", "_")
        .replace("/", "_")
        .replace("+", "plus")
    )


def comparison_prefix(cell_type: str, exclude_leiden: list[str]) -> str:
    base = f"{safe_label(cell_type)}_control_vs_injured"
    if exclude_leiden:
        base += "_exclude_leiden" + "_".join(str(x) for x in exclude_leiden)
    return base


def comparison_title(cell_type: str, exclude_leiden: list[str]) -> str:
    title = f"{cell_type} volcano: Control vs injured"
    if exclude_leiden:
        title += ", excluding Leiden " + "/".join(str(x) for x in exclude_leiden)
    return title


def rank_groups_to_frame(adata: sc.AnnData, key: str, group: str) -> pd.DataFrame:
    result = adata.uns[key]
    names = pd.DataFrame(result["names"])
    scores = pd.DataFrame(result["scores"])
    logfc = pd.DataFrame(result["logfoldchanges"])
    pvals = pd.DataFrame(result["pvals"])
    pvals_adj = pd.DataFrame(result["pvals_adj"])
    pts = result.get("pts")
    pts_rest = result.get("pts_rest")

    rows = []
    for rank, gene in enumerate(names[group].astype(str)):
        row = {
            "rank": rank + 1,
            "gene": gene,
            "score": float(scores.loc[rank, group]),
            "avg_log2FC_injured_vs_control": float(logfc.loc[rank, group]),
            "p_value": float(pvals.loc[rank, group]),
            "p_adj": float(pvals_adj.loc[rank, group]),
        }
        if pts is not None:
            row["pct_in_injured"] = float(pts.loc[gene, group])
        if pts_rest is not None:
            row["pct_in_control"] = float(pts_rest.loc[gene, group])
        rows.append(row)
    return pd.DataFrame(rows)


def add_detection_fractions(adata: sc.AnnData, deg: pd.DataFrame) -> pd.DataFrame:
    """Add detected-cell fractions for Control and injured groups.

    Scanpy may not populate pts_rest for every rank_genes_groups call/version, so compute
    these directly to keep the prevalence filter stable.
    """
    if adata.raw is not None:
        expression = adata.raw.X
        var_names = pd.Index(adata.raw.var_names.astype(str))
    else:
        expression = adata.X
        var_names = pd.Index(adata.var_names.astype(str))

    control_mask = adata.obs["_comparison"].astype(str).eq("Control").to_numpy()
    injured_mask = adata.obs["_comparison"].astype(str).eq("Injured").to_numpy()
    gene_to_idx = {gene: idx for idx, gene in enumerate(var_names)}
    gene_indices = [gene_to_idx.get(str(gene)) for gene in deg["gene"]]

    pct_control = np.full(deg.shape[0], np.nan)
    pct_injured = np.full(deg.shape[0], np.nan)
    valid_positions = [i for i, idx in enumerate(gene_indices) if idx is not None]
    if valid_positions:
        valid_indices = np.array([gene_indices[i] for i in valid_positions], dtype=int)
        control_expr = expression[control_mask][:, valid_indices]
        injured_expr = expression[injured_mask][:, valid_indices]
        if sparse.issparse(control_expr):
            control_frac = np.asarray((control_expr > 0).mean(axis=0)).ravel()
            injured_frac = np.asarray((injured_expr > 0).mean(axis=0)).ravel()
        else:
            control_frac = (np.asarray(control_expr) > 0).mean(axis=0)
            injured_frac = (np.asarray(injured_expr) > 0).mean(axis=0)
        pct_control[valid_positions] = control_frac
        pct_injured[valid_positions] = injured_frac

    deg = deg.copy()
    deg["pct_in_control"] = pct_control
    deg["pct_in_injured"] = pct_injured
    deg["max_pct_in_any_group"] = deg[["pct_in_injured", "pct_in_control"]].max(axis=1)
    return deg


def plot_volcano(
    deg: pd.DataFrame,
    figures_dir: Path,
    fmt: str,
    dpi: int,
    padj_threshold: float,
    logfc_threshold: float,
    label_top_n: int,
    title: str,
    output_prefix: str,
    output_suffix: str = "",
) -> None:
    plot_data = deg.copy()
    min_positive = plot_data.loc[plot_data["p_adj"] > 0, "p_adj"].min()
    if pd.isna(min_positive):
        min_positive = 1e-300
    plot_data["p_adj_for_plot"] = plot_data["p_adj"].clip(lower=min_positive)
    plot_data["minus_log10_padj"] = -np.log10(plot_data["p_adj_for_plot"])
    plot_data["direction"] = "Not significant"
    up_mask = (
        (plot_data["p_adj"] <= padj_threshold)
        & (plot_data["avg_log2FC_injured_vs_control"] >= logfc_threshold)
    )
    down_mask = (
        (plot_data["p_adj"] <= padj_threshold)
        & (plot_data["avg_log2FC_injured_vs_control"] <= -logfc_threshold)
    )
    plot_data.loc[up_mask, "direction"] = "Higher in injured"
    plot_data.loc[down_mask, "direction"] = "Higher in Control"

    colors = {
        "Not significant": "#bdbdbd",
        "Higher in injured": "#d95f02",
        "Higher in Control": "#1b9e77",
    }
    order = ["Not significant", "Higher in Control", "Higher in injured"]

    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    for direction in order:
        group = plot_data.loc[plot_data["direction"].eq(direction)]
        ax.scatter(
            group["avg_log2FC_injured_vs_control"],
            group["minus_log10_padj"],
            s=8 if direction == "Not significant" else 12,
            c=colors[direction],
            alpha=0.45 if direction == "Not significant" else 0.75,
            linewidths=0,
            label=f"{direction} (n={len(group)})",
        )

    ax.axvline(logfc_threshold, color="0.3", linestyle="--", linewidth=0.8)
    ax.axvline(-logfc_threshold, color="0.3", linestyle="--", linewidth=0.8)
    ax.axhline(-np.log10(padj_threshold), color="0.3", linestyle="--", linewidth=0.8)

    label_data = (
        plot_data.loc[up_mask | down_mask]
        .assign(abs_logfc=lambda x: x["avg_log2FC_injured_vs_control"].abs())
        .sort_values(["p_adj", "abs_logfc"], ascending=[True, False])
        .head(label_top_n)
    )
    for _, row in label_data.iterrows():
        ax.text(
            row["avg_log2FC_injured_vs_control"],
            row["minus_log10_padj"],
            row["gene"],
            fontsize=7,
            ha="left" if row["avg_log2FC_injured_vs_control"] >= 0 else "right",
            va="bottom",
        )

    ax.set_xlabel("avg log2FC: injured (LD + NMDA) vs Control")
    ax.set_ylabel("-log10 adjusted p-value")
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=8, bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(
        figures_dir / f"{output_prefix}_volcano{output_suffix}.{fmt}",
        dpi=dpi,
    )
    plt.close(fig)


def plot_readable_volcano(
    deg: pd.DataFrame,
    figures_dir: Path,
    fmt: str,
    dpi: int,
    padj_threshold: float,
    logfc_threshold: float,
    label_top_n: int,
    x_limit: float,
    y_limit: float,
    min_label_pct: float,
    title: str,
    output_prefix: str,
    output_suffix: str = "",
) -> None:
    plot_data = deg.copy()
    min_positive = plot_data.loc[plot_data["p_adj"] > 0, "p_adj"].min()
    if pd.isna(min_positive):
        min_positive = 1e-300
    plot_data["p_adj_for_plot"] = plot_data["p_adj"].clip(lower=min_positive)
    plot_data["minus_log10_padj"] = -np.log10(plot_data["p_adj_for_plot"])
    plot_data["x_plot"] = plot_data["avg_log2FC_injured_vs_control"].clip(-x_limit, x_limit)
    plot_data["y_plot"] = plot_data["minus_log10_padj"].clip(upper=y_limit)
    plot_data["direction"] = "Not significant"
    up_mask = (
        (plot_data["p_adj"] <= padj_threshold)
        & (plot_data["avg_log2FC_injured_vs_control"] >= logfc_threshold)
    )
    down_mask = (
        (plot_data["p_adj"] <= padj_threshold)
        & (plot_data["avg_log2FC_injured_vs_control"] <= -logfc_threshold)
    )
    plot_data.loc[up_mask, "direction"] = "Higher in injured"
    plot_data.loc[down_mask, "direction"] = "Higher in Control"

    colors = {
        "Not significant": "#c9c9c9",
        "Higher in injured": "#d95f02",
        "Higher in Control": "#1b9e77",
    }

    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    for direction in ["Not significant", "Higher in Control", "Higher in injured"]:
        group = plot_data.loc[plot_data["direction"].eq(direction)]
        ax.scatter(
            group["x_plot"],
            group["y_plot"],
            s=8 if direction == "Not significant" else 13,
            c=colors[direction],
            alpha=0.35 if direction == "Not significant" else 0.75,
            linewidths=0,
            label=f"{direction} (n={len(group)})",
        )

    ax.axvline(logfc_threshold, color="0.3", linestyle="--", linewidth=0.8)
    ax.axvline(-logfc_threshold, color="0.3", linestyle="--", linewidth=0.8)
    ax.axhline(-np.log10(padj_threshold), color="0.3", linestyle="--", linewidth=0.8)

    expressed_mask = (
        plot_data[["pct_in_injured", "pct_in_control"]].max(axis=1, skipna=True) >= min_label_pct
        if {"pct_in_injured", "pct_in_control"}.issubset(plot_data.columns)
        else pd.Series(True, index=plot_data.index)
    )
    label_data = (
        plot_data.loc[(up_mask | down_mask) & expressed_mask]
        .assign(abs_logfc=lambda x: x["avg_log2FC_injured_vs_control"].abs())
        .sort_values(["p_adj", "abs_logfc"], ascending=[True, False])
        .head(label_top_n)
    )
    for _, row in label_data.iterrows():
        ax.text(
            row["x_plot"],
            row["y_plot"],
            row["gene"],
            fontsize=7,
            ha="left" if row["avg_log2FC_injured_vs_control"] >= 0 else "right",
            va="bottom",
        )

    ax.set_xlim(-x_limit - 0.2, x_limit + 0.2)
    ax.set_ylim(-1, y_limit + 3)
    ax.set_xlabel("avg log2FC: injured (LD + NMDA) vs Control")
    ax.set_ylabel("-log10 adjusted p-value")
    ax.set_title(title)
    ax.text(
        0.01,
        0.01,
        f"display capped at +/-{x_limit:g} log2FC and {y_limit:g} -log10(padj)",
        transform=ax.transAxes,
        fontsize=7,
        color="0.35",
        ha="left",
        va="bottom",
    )
    ax.legend(frameon=False, fontsize=8, bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(
        figures_dir / f"{output_prefix}_volcano_readable{output_suffix}.{fmt}",
        dpi=dpi,
    )
    plt.close(fig)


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

    obs = adata.obs.copy()
    obs["_condition"] = normalize_labels(obs[condition_column])
    obs["_cell_type"] = normalize_labels(obs[cell_type_column])
    obs["_leiden"] = normalize_labels(obs[args.leiden_key])

    active_exclude_leiden = [] if args.disable_leiden_exclusion else [str(value) for value in args.exclude_leiden]
    exclude_leiden = set(active_exclude_leiden)
    output_prefix = comparison_prefix(args.cell_type, active_exclude_leiden)
    title = comparison_title(args.cell_type, active_exclude_leiden)
    condition_keep = {args.control_label, *args.injured_labels}
    keep_mask = (
        obs["_cell_type"].eq(args.cell_type)
        & obs["_condition"].isin(condition_keep)
    )
    if exclude_leiden:
        keep_mask = keep_mask & ~obs["_leiden"].isin(exclude_leiden)
    rod = adata[keep_mask.to_numpy()].copy()
    rod_obs = obs.loc[keep_mask].copy()
    rod.obs["_condition"] = rod_obs["_condition"].to_numpy()
    rod.obs["_cell_type"] = rod_obs["_cell_type"].to_numpy()
    rod.obs["_leiden"] = rod_obs["_leiden"].to_numpy()
    rod.obs["_comparison"] = np.where(
        rod.obs["_condition"].eq(args.control_label),
        "Control",
        "Injured",
    )

    cell_counts = (
        rod.obs.groupby(["_comparison", "_condition"], observed=False)
        .size()
        .reset_index(name="n_cells")
        .rename(columns={"_comparison": "comparison", "_condition": "condition"})
    )
    leiden_counts = (
        rod.obs.groupby(["_comparison", "_condition", "_leiden"], observed=False)
        .size()
        .reset_index(name="n_cells")
        .rename(columns={"_comparison": "comparison", "_condition": "condition", "_leiden": "leiden"})
        .sort_values(["comparison", "condition", "n_cells"], ascending=[True, True, False])
    )
    cell_counts.to_csv(tables_dir / "rod_control_vs_injured_cell_counts.csv", index=False)
    leiden_counts.to_csv(tables_dir / "rod_control_vs_injured_leiden_counts_after_exclusion.csv", index=False)

    sc.tl.rank_genes_groups(
        rod,
        groupby="_comparison",
        groups=["Injured"],
        reference="Control",
        method=args.rank_method,
        use_raw=rod.raw is not None,
        pts=True,
        key_added="rod_injured_vs_control",
    )
    deg = rank_groups_to_frame(rod, "rod_injured_vs_control", "Injured")
    deg["comparison"] = "Injured_vs_Control"
    deg["cell_type"] = args.cell_type
    deg["excluded_leiden"] = ";".join(active_exclude_leiden)
    deg = add_detection_fractions(rod, deg)
    deg.to_csv(tables_dir / f"{output_prefix}_deg_all.csv", index=False)

    pct_mask = deg["max_pct_in_any_group"].ge(args.min_pct_any_group)
    deg_pct_filtered = deg.loc[pct_mask].copy()
    pct_label = f"pct{int(round(args.min_pct_any_group * 100)):03d}"
    deg_pct_filtered.to_csv(
        tables_dir / f"{output_prefix}_deg_{pct_label}.csv",
        index=False,
    )

    significant = deg.loc[
        (deg["p_adj"] <= args.padj_threshold)
        & (deg["avg_log2FC_injured_vs_control"].abs() >= args.logfc_threshold)
    ].copy()
    significant.to_csv(
        tables_dir / f"{output_prefix}_deg_significant.csv",
        index=False,
    )
    significant_pct_filtered = deg_pct_filtered.loc[
        (deg_pct_filtered["p_adj"] <= args.padj_threshold)
        & (deg_pct_filtered["avg_log2FC_injured_vs_control"].abs() >= args.logfc_threshold)
    ].copy()
    significant_pct_filtered.to_csv(
        tables_dir / f"{output_prefix}_deg_significant_{pct_label}.csv",
        index=False,
    )

    run_params = pd.DataFrame(
        [
            {
                "input_h5ad": args.h5ad,
                "condition_column": condition_column,
                "cell_type_column": cell_type_column,
                "leiden_column": args.leiden_key,
                "cell_type": args.cell_type,
                "control_label": args.control_label,
                "injured_labels": ";".join(args.injured_labels),
                "excluded_leiden": ";".join(active_exclude_leiden),
                "rank_method": args.rank_method,
                "use_raw": bool(rod.raw is not None),
                "padj_threshold": args.padj_threshold,
                "logfc_threshold": args.logfc_threshold,
                "min_pct_any_group": args.min_pct_any_group,
                "n_cells": int(rod.n_obs),
                "n_genes_tested": int(deg.shape[0]),
                "n_genes_after_pct_filter": int(deg_pct_filtered.shape[0]),
                "n_significant": int(significant.shape[0]),
                "n_significant_after_pct_filter": int(significant_pct_filtered.shape[0]),
            }
        ]
    )
    run_params.to_csv(tables_dir / "rod_control_vs_injured_volcano_run_parameters.csv", index=False)

    plot_volcano(
        deg,
        figures_dir,
        args.figure_format,
        args.dpi,
        args.padj_threshold,
        args.logfc_threshold,
        args.label_top_n,
        title,
        output_prefix,
    )
    plot_readable_volcano(
        deg,
        figures_dir,
        args.figure_format,
        args.dpi,
        args.padj_threshold,
        args.logfc_threshold,
        args.label_top_n,
        args.readable_x_limit,
        args.readable_y_limit,
        args.min_label_pct,
        title,
        output_prefix,
    )
    plot_volcano(
        deg_pct_filtered,
        figures_dir,
        args.figure_format,
        args.dpi,
        args.padj_threshold,
        args.logfc_threshold,
        args.label_top_n,
        title,
        output_prefix,
        output_suffix=f"_{pct_label}",
    )
    plot_readable_volcano(
        deg_pct_filtered,
        figures_dir,
        args.figure_format,
        args.dpi,
        args.padj_threshold,
        args.logfc_threshold,
        args.label_top_n,
        args.readable_x_limit,
        args.readable_y_limit,
        args.min_label_pct,
        title,
        output_prefix,
        output_suffix=f"_{pct_label}",
    )

    print(tables_dir.resolve())
    print(figures_dir.resolve())
    print((tables_dir / f"{output_prefix}_deg_all.csv").resolve())
    print((figures_dir / f"{output_prefix}_volcano.{args.figure_format}").resolve())


if __name__ == "__main__":
    main()
