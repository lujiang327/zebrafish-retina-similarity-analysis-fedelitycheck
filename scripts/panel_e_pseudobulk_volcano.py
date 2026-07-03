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
from scipy.stats import ttest_ind
from statsmodels.stats.multitest import multipletests

from fidelity_utils import load_config, normalize_labels, resolve_metadata_columns, setup_logging
from panel_d_fidelity_marker_violin import DEFAULT_H5AD


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sample-level pseudobulk volcano for Control vs injured cells."
    )
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--h5ad", default=DEFAULT_H5AD)
    parser.add_argument("--tables-dir", default="results/tables/panel_e_rod_pseudobulk_volcano")
    parser.add_argument("--figures-dir", default="results/figures/panel_e_rod_pseudobulk_volcano")
    parser.add_argument("--condition-key", default=None)
    parser.add_argument("--cell-type-key", default=None)
    parser.add_argument("--sample-key", default="sample")
    parser.add_argument("--leiden-key", default="leiden")
    parser.add_argument("--cell-type", default="Rod")
    parser.add_argument("--control-label", default="Control")
    parser.add_argument("--injured-labels", nargs="+", default=["LD", "NMDA"])
    parser.add_argument("--exclude-leiden", nargs="+", default=["30", "86"])
    parser.add_argument("--disable-leiden-exclusion", action="store_true")
    parser.add_argument("--min-cells-per-pseudobulk", type=int, default=10)
    parser.add_argument("--min-pct-any-group", type=float, default=0.25)
    parser.add_argument("--padj-threshold", type=float, default=0.05)
    parser.add_argument("--logfc-threshold", type=float, default=0.5)
    parser.add_argument("--label-top-n", type=int, default=12)
    parser.add_argument("--label-genes-file", default=None)
    parser.add_argument("--label-column", default="Label")
    parser.add_argument("--label-output-suffix", default="manual_labels")
    parser.add_argument("--x-limit", type=float, default=6.0)
    parser.add_argument("--y-limit", type=float, default=80.0)
    parser.add_argument("--figure-format", default="png")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def safe_label(value: str) -> str:
    return str(value).strip().lower().replace(" ", "_").replace("/", "_")


def load_label_genes(path: str | None, label_column: str) -> list[str]:
    if not path:
        return []
    table = pd.read_csv(path)
    if "gene" not in table.columns:
        raise KeyError(f"Label gene file must contain a gene column: {path}")
    if label_column not in table.columns:
        raise KeyError(f"Label gene file must contain {label_column!r} column: {path}")
    mask = table[label_column].fillna("").astype(str).str.strip().str.lower().isin(
        {"yes", "y", "true", "1", "x"}
    )
    return table.loc[mask, "gene"].dropna().astype(str).drop_duplicates().tolist()


def bh_adjust(p_values: np.ndarray) -> np.ndarray:
    valid = np.isfinite(p_values)
    adjusted = np.full(p_values.shape, np.nan, dtype=float)
    if valid.any():
        adjusted[valid] = multipletests(p_values[valid], method="fdr_bh")[1]
    return adjusted


def mean_by_mask(matrix, mask: np.ndarray) -> np.ndarray:
    subset = matrix[mask]
    if sparse.issparse(subset):
        return np.asarray(subset.mean(axis=0)).ravel()
    return np.asarray(subset).mean(axis=0)


def fraction_by_mask(matrix, mask: np.ndarray) -> np.ndarray:
    subset = matrix[mask]
    if sparse.issparse(subset):
        return np.asarray((subset > 0).mean(axis=0)).ravel()
    return (np.asarray(subset) > 0).mean(axis=0)


def plot_volcano(
    deg: pd.DataFrame,
    figures_dir: Path,
    output_prefix: str,
    fmt: str,
    dpi: int,
    padj_threshold: float,
    logfc_threshold: float,
    x_limit: float,
    y_limit: float,
    label_top_n: int,
    label_genes: list[str] | None = None,
    output_suffix: str = "",
) -> None:
    plot_data = deg.copy()
    min_positive = plot_data.loc[plot_data["p_adj"] > 0, "p_adj"].min()
    if pd.isna(min_positive):
        min_positive = 1e-300
    plot_data["minus_log10_padj"] = -np.log10(plot_data["p_adj"].clip(lower=min_positive))
    plot_data["x_plot"] = plot_data["pseudobulk_log2FC_injured_vs_control"].clip(-x_limit, x_limit)
    plot_data["y_plot"] = plot_data["minus_log10_padj"].clip(upper=y_limit)

    up = (
        (plot_data["p_adj"] <= padj_threshold)
        & (plot_data["pseudobulk_log2FC_injured_vs_control"] >= logfc_threshold)
    )
    down = (
        (plot_data["p_adj"] <= padj_threshold)
        & (plot_data["pseudobulk_log2FC_injured_vs_control"] <= -logfc_threshold)
    )
    plot_data["direction"] = "Not significant"
    plot_data.loc[up, "direction"] = "Higher in injured"
    plot_data.loc[down, "direction"] = "Higher in Control"

    colors = {
        "Not significant": "#c9c9c9",
        "Higher in Control": "#1b9e77",
        "Higher in injured": "#d95f02",
    }
    fig, ax = plt.subplots(figsize=(8.4, 5.8))
    for direction in ["Not significant", "Higher in Control", "Higher in injured"]:
        group = plot_data.loc[plot_data["direction"].eq(direction)]
        ax.scatter(
            group["x_plot"],
            group["y_plot"],
            s=18 if direction != "Not significant" else 12,
            c=colors[direction],
            alpha=0.75 if direction != "Not significant" else 0.35,
            linewidths=0,
            label=f"{direction} (n={len(group)})",
        )

    if label_genes:
        label_set = set(label_genes)
        label_data = plot_data.loc[plot_data["gene"].astype(str).isin(label_set)].copy()
        label_data["label_order"] = label_data["gene"].map({gene: i for i, gene in enumerate(label_genes)})
        label_data = label_data.sort_values("label_order")
    else:
        label_data = (
            plot_data.loc[up | down]
            .assign(abs_logfc=lambda x: x["pseudobulk_log2FC_injured_vs_control"].abs())
            .sort_values(["p_adj", "abs_logfc"], ascending=[True, False])
            .head(label_top_n)
        )

    if label_genes:
        sides = [
            (label_data[label_data["pseudobulk_log2FC_injured_vs_control"] < 0], -1),
            (label_data[label_data["pseudobulk_log2FC_injured_vs_control"] >= 0], 1),
        ]
        for side_data, side in sides:
            side_data = side_data.sort_values("y_plot", ascending=False)
            if side_data.empty:
                continue
            y_positions = np.linspace(y_limit - 0.55, 1.55, side_data.shape[0])
            for (_, row), label_y in zip(side_data.iterrows(), y_positions):
                label_x = side * (x_limit * 0.64)
                ax.annotate(
                    row["gene"],
                    xy=(row["x_plot"], row["y_plot"]),
                    xytext=(label_x, label_y),
                    textcoords="data",
                    fontsize=7,
                    ha="right" if side > 0 else "left",
                    va="center",
                    arrowprops={
                        "arrowstyle": "-",
                        "color": "0.35",
                        "lw": 0.6,
                        "shrinkA": 0,
                        "shrinkB": 2,
                    },
                    bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.78},
                    annotation_clip=False,
                )
    else:
        for _, row in label_data.iterrows():
            ax.text(
                row["x_plot"],
                row["y_plot"],
                row["gene"],
                fontsize=7,
                ha="left" if row["pseudobulk_log2FC_injured_vs_control"] >= 0 else "right",
                va="bottom",
            )

    ax.axvline(logfc_threshold, color="0.3", linestyle="--", linewidth=0.8)
    ax.axvline(-logfc_threshold, color="0.3", linestyle="--", linewidth=0.8)
    ax.axhline(-np.log10(padj_threshold), color="0.3", linestyle="--", linewidth=0.8)
    ax.set_xlim(-x_limit - 0.2, x_limit + 0.2)
    ax.set_ylim(0, y_limit)
    ax.set_xlabel("pseudobulk log2FC: injured (LD + NMDA) vs Control")
    ax.set_ylabel("-log10 adjusted p-value")
    ax.set_title("Pseudobulk volcano: Control vs injured")
    ax.legend(frameon=False, fontsize=8, bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(figures_dir / f"{output_prefix}{output_suffix}_volcano.{fmt}", dpi=dpi)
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
    obs["_sample"] = normalize_labels(obs[args.sample_key])
    obs["_leiden"] = normalize_labels(obs[args.leiden_key])

    active_exclude_leiden = [] if args.disable_leiden_exclusion else [str(x) for x in args.exclude_leiden]
    keep = (
        obs["_cell_type"].eq(args.cell_type)
        & obs["_condition"].isin({args.control_label, *args.injured_labels})
    )
    if active_exclude_leiden:
        keep = keep & ~obs["_leiden"].isin(set(active_exclude_leiden))

    adata_sub = adata[keep.to_numpy()].copy()
    obs_sub = obs.loc[keep].copy()
    obs_sub["_comparison"] = np.where(obs_sub["_condition"].eq(args.control_label), "Control", "Injured")
    obs_sub["_pseudobulk_id"] = obs_sub["_sample"] + "_" + obs_sub["_condition"]

    expression = adata_sub.raw.X if adata_sub.raw is not None else adata_sub.X
    var_names = np.asarray((adata_sub.raw.var_names if adata_sub.raw is not None else adata_sub.var_names).astype(str))

    pseudobulk_rows = []
    pseudobulk_matrix = []
    for pb_id, group in obs_sub.groupby("_pseudobulk_id", sort=True):
        if group.shape[0] < args.min_cells_per_pseudobulk:
            continue
        mask = obs_sub.index.isin(group.index)
        pseudobulk_matrix.append(mean_by_mask(expression, mask))
        pseudobulk_rows.append(
            {
                "pseudobulk_id": pb_id,
                "sample": group["_sample"].iloc[0],
                "condition": group["_condition"].iloc[0],
                "comparison": group["_comparison"].iloc[0],
                "n_cells": int(group.shape[0]),
            }
        )

    pseudobulk = pd.DataFrame(pseudobulk_rows)
    pb_matrix = np.vstack(pseudobulk_matrix)
    pseudobulk.to_csv(tables_dir / "pseudobulk_sample_counts.csv", index=False)

    control_idx = pseudobulk["comparison"].eq("Control").to_numpy()
    injured_idx = pseudobulk["comparison"].eq("Injured").to_numpy()
    if control_idx.sum() < 2 or injured_idx.sum() < 2:
        raise ValueError(
            f"Need at least 2 Control and 2 Injured pseudobulks; got "
            f"Control={control_idx.sum()}, Injured={injured_idx.sum()}."
        )

    control_mean = pb_matrix[control_idx].mean(axis=0)
    injured_mean = pb_matrix[injured_idx].mean(axis=0)
    logfc = injured_mean - control_mean
    _, p_values = ttest_ind(pb_matrix[injured_idx], pb_matrix[control_idx], axis=0, equal_var=False, nan_policy="omit")
    p_adj = bh_adjust(np.asarray(p_values, dtype=float))

    control_cell_mask = obs_sub["_comparison"].eq("Control").to_numpy()
    injured_cell_mask = obs_sub["_comparison"].eq("Injured").to_numpy()
    pct_control = fraction_by_mask(expression, control_cell_mask)
    pct_injured = fraction_by_mask(expression, injured_cell_mask)
    max_pct = np.maximum(pct_control, pct_injured)

    deg = pd.DataFrame(
        {
            "gene": var_names,
            "pseudobulk_log2FC_injured_vs_control": logfc,
            "p_value": p_values,
            "p_adj": p_adj,
            "mean_pseudobulk_control": control_mean,
            "mean_pseudobulk_injured": injured_mean,
            "pct_in_control_cells": pct_control,
            "pct_in_injured_cells": pct_injured,
            "max_pct_in_any_group": max_pct,
        }
    ).sort_values(["p_adj", "p_value"], na_position="last")

    output_prefix = f"{safe_label(args.cell_type)}_pseudobulk_control_vs_injured"
    deg.to_csv(tables_dir / f"{output_prefix}_deg_all.csv", index=False)
    filtered = deg.loc[deg["max_pct_in_any_group"] >= args.min_pct_any_group].copy()
    pct_label = f"pct{int(round(args.min_pct_any_group * 100)):03d}"
    filtered.to_csv(tables_dir / f"{output_prefix}_deg_{pct_label}.csv", index=False)
    significant = filtered.loc[
        (filtered["p_adj"] <= args.padj_threshold)
        & (filtered["pseudobulk_log2FC_injured_vs_control"].abs() >= args.logfc_threshold)
    ].copy()
    significant.to_csv(tables_dir / f"{output_prefix}_deg_significant_{pct_label}.csv", index=False)

    run_params = pd.DataFrame(
        [
            {
                "input_h5ad": args.h5ad,
                "cell_type": args.cell_type,
                "condition_column": condition_column,
                "cell_type_column": cell_type_column,
                "sample_column": args.sample_key,
                "control_label": args.control_label,
                "injured_labels": ";".join(args.injured_labels),
                "excluded_leiden": ";".join(active_exclude_leiden),
                "expression_source": "raw.X" if adata_sub.raw is not None else "X",
                "pseudobulk_value": "mean expression per sample_condition",
                "test": "Welch t-test across pseudobulk groups",
                "n_control_pseudobulks": int(control_idx.sum()),
                "n_injured_pseudobulks": int(injured_idx.sum()),
                "min_cells_per_pseudobulk": args.min_cells_per_pseudobulk,
                "min_pct_any_group": args.min_pct_any_group,
                "padj_threshold": args.padj_threshold,
                "logfc_threshold": args.logfc_threshold,
                "n_genes_tested": int(deg.shape[0]),
                "n_genes_after_pct_filter": int(filtered.shape[0]),
                "n_significant_after_pct_filter": int(significant.shape[0]),
            }
        ]
    )
    run_params.to_csv(tables_dir / "pseudobulk_volcano_run_parameters.csv", index=False)

    label_genes = load_label_genes(args.label_genes_file, args.label_column)
    label_output_suffix = ""
    if label_genes:
        label_table = pd.DataFrame({"gene": label_genes})
        label_table["present_in_filtered_table"] = label_table["gene"].isin(set(filtered["gene"].astype(str)))
        label_table.to_csv(tables_dir / f"{output_prefix}_{pct_label}_label_genes.csv", index=False)
        label_output_suffix = f"_{safe_label(args.label_output_suffix)}"

    plot_volcano(
        filtered,
        figures_dir,
        f"{output_prefix}_{pct_label}",
        args.figure_format,
        args.dpi,
        args.padj_threshold,
        args.logfc_threshold,
        args.x_limit,
        args.y_limit,
        args.label_top_n,
        label_genes=label_genes,
        output_suffix=label_output_suffix,
    )

    print(tables_dir.resolve())
    print(figures_dir.resolve())
    print((tables_dir / f"{output_prefix}_deg_significant_{pct_label}.csv").resolve())
    print((figures_dir / f"{output_prefix}_{pct_label}{label_output_suffix}_volcano.{args.figure_format}").resolve())


if __name__ == "__main__":
    main()
