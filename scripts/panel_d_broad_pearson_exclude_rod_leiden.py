#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import scanpy as sc
import seaborn as sns

from fidelity_utils import (
    get_expression_source,
    load_config,
    normalize_labels,
    resolve_metadata_columns,
    setup_logging,
)
from panel_d_fidelity_marker_violin import (
    DEFAULT_CELL_TYPES,
    DEFAULT_H5AD,
    build_control_marker_table,
    filter_markers,
    score_cells,
    summarize_scores,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Panel D broad Pearson fidelity after excluding specified Rod Leiden clusters "
            "in memory only."
        )
    )
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--h5ad", default=DEFAULT_H5AD)
    parser.add_argument(
        "--marker-rankings",
        default=(
            "results/tables/panel_d_fidelity_marker_violin_fc1_other025/"
            "panel_d_control_marker_rankings_all.csv"
        ),
    )
    parser.add_argument(
        "--tables-dir",
        default="results/tables/panel_d_broad_pearson_exclude_rod_leiden30_86",
    )
    parser.add_argument(
        "--figures-dir",
        default="results/figures/panel_d_broad_pearson_exclude_rod_leiden30_86",
    )
    parser.add_argument("--cell-types", nargs="+", default=DEFAULT_CELL_TYPES)
    parser.add_argument("--plot-conditions", nargs="+", default=["Control", "LD", "NMDA"])
    parser.add_argument("--control-label", default=None)
    parser.add_argument("--condition-key", default=None)
    parser.add_argument("--cell-type-key", default=None)
    parser.add_argument("--leiden-key", default="leiden")
    parser.add_argument("--exclude-cell-type", default="Rod")
    parser.add_argument("--exclude-leiden", nargs="+", default=["30", "86"])
    parser.add_argument("--metric", choices=["pearson", "spearman", "cosine"], default="pearson")
    parser.add_argument("--min-avg-log2fc", type=float, default=0.0)
    parser.add_argument("--min-pct-target", type=float, default=0.05)
    parser.add_argument("--max-pct-other", type=float, default=1.0)
    parser.add_argument("--max-p-adj", type=float, default=0.05)
    parser.add_argument("--min-genes", type=int, default=10)
    parser.add_argument("--max-genes", type=int, default=2000)
    parser.add_argument("--rank-method", default="wilcoxon")
    parser.add_argument("--recompute-markers", action="store_true")
    parser.add_argument("--figure-format", default="png")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def plot_violin(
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

    fig_width = max(9.0, 1.55 * len(cell_types) + 2.5)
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
    ax.set_ylabel(f"{metric.title()} similarity to Control centroid")
    ax.set_title("Panel D broad Pearson fidelity, excluding Rod Leiden 30/86")
    ax.tick_params(axis="x", labelrotation=35)
    ax.legend(title="Condition", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(
        figures_dir / f"panel_d_broad_pearson_exclude_rod_leiden30_86_violin.{fmt}",
        dpi=dpi,
        bbox_inches="tight",
    )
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
    grid.fig.suptitle("Panel D broad Pearson fidelity, excluding Rod Leiden 30/86", y=1.05)
    grid.fig.savefig(
        figures_dir / f"panel_d_broad_pearson_exclude_rod_leiden30_86_violin_facets.{fmt}",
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
    obs["_leiden"] = normalize_labels(obs[args.leiden_key])

    exclude_leiden = {str(x) for x in args.exclude_leiden}
    exclude_mask = obs["_cell_type"].eq(args.exclude_cell_type) & obs["_leiden"].isin(exclude_leiden)
    keep_mask = ~exclude_mask.to_numpy()
    expression = expression[keep_mask]
    obs = obs.loc[keep_mask].copy()

    control_label = args.control_label or config.get("metadata", {}).get("control_label", "Control")
    cell_types = [ct for ct in args.cell_types if ct in set(obs["_cell_type"])]
    if args.recompute_markers:
        control_mask = (obs["_condition"] == control_label).to_numpy()
        markers = build_control_marker_table(
            expression=expression,
            var_names=var_names,
            obs=obs,
            control_mask=control_mask,
            cell_types=cell_types,
            rank_method=args.rank_method,
        )
        markers.to_csv(
            tables_dir / "panel_d_control_marker_rankings_recomputed_after_exclusion.csv",
            index=False,
        )
    else:
        markers = pd.read_csv(args.marker_rankings)
    selected_markers, marker_summary = filter_markers(
        markers,
        min_avg_log2fc=args.min_avg_log2fc,
        min_pct_target=args.min_pct_target,
        max_pct_other=args.max_pct_other,
        max_p_adj=args.max_p_adj,
        min_genes=args.min_genes,
        max_genes=args.max_genes,
    )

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
    summary = summarize_scores(scores)

    excluded_counts = (
        adata.obs.assign(
            _condition=normalize_labels(adata.obs[condition_column]),
            _cell_type=normalize_labels(adata.obs[cell_type_column]),
            _leiden=normalize_labels(adata.obs[args.leiden_key]),
        )
        .loc[lambda x: x["_cell_type"].eq(args.exclude_cell_type) & x["_leiden"].isin(exclude_leiden)]
        .groupby(["_condition", "_leiden"], observed=False)
        .size()
        .rename("n_excluded_cells")
        .reset_index()
        .rename(columns={"_condition": "condition", "_leiden": "leiden"})
    )

    selected_markers.to_csv(tables_dir / "panel_d_selected_markers_fc0_pct005_no_other.csv", index=False)
    marker_summary.to_csv(tables_dir / "panel_d_marker_summary_fc0_pct005_no_other.csv", index=False)
    scores.to_csv(tables_dir / "panel_d_broad_pearson_scores_exclude_rod_leiden30_86.csv", index=False)
    summary.to_csv(tables_dir / "panel_d_broad_pearson_summary_exclude_rod_leiden30_86.csv", index=False)
    skipped.to_csv(tables_dir / "panel_d_broad_pearson_skipped_exclude_rod_leiden30_86.csv", index=False)
    excluded_counts.to_csv(tables_dir / "panel_d_excluded_rod_leiden30_86_counts.csv", index=False)

    run_params = pd.DataFrame(
        [
            {
                "input_h5ad": args.h5ad,
                "marker_rankings": args.marker_rankings,
                "condition_column": condition_column,
                "cell_type_column": cell_type_column,
                "leiden_column": args.leiden_key,
                "excluded_cell_type": args.exclude_cell_type,
                "excluded_leiden": ";".join(args.exclude_leiden),
                "n_excluded_cells": int(exclude_mask.sum()),
                "plot_conditions": ";".join(args.plot_conditions),
                "cell_types": ";".join(cell_types),
                "expression_source": expression_source,
                "metric": args.metric,
                "min_avg_log2FC": args.min_avg_log2fc,
                "min_pct_target": args.min_pct_target,
                "max_pct_other": args.max_pct_other,
                "max_p_adj": args.max_p_adj,
                "min_genes": args.min_genes,
                "max_genes": args.max_genes,
                "rank_method": args.rank_method,
                "recompute_markers": args.recompute_markers,
            }
        ]
    )
    run_params.to_csv(tables_dir / "panel_d_broad_pearson_exclude_rod_leiden30_86_run_parameters.csv", index=False)

    plot_violin(scores, cell_types, args.plot_conditions, args.metric, figures_dir, args.dpi, args.figure_format)

    print(tables_dir.resolve())
    print(figures_dir.resolve())
    print((tables_dir / "panel_d_broad_pearson_summary_exclude_rod_leiden30_86.csv").resolve())
    print((figures_dir / f"panel_d_broad_pearson_exclude_rod_leiden30_86_violin.{args.figure_format}").resolve())


if __name__ == "__main__":
    main()
