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
    filter_markers,
    score_cells,
    summarize_scores,
)


GENE_SETS = [
    {
        "gene_set": "fc0.1_pct0.10_other0.5_padj0.05",
        "min_avg_log2fc": 0.1,
        "min_pct_target": 0.10,
        "max_pct_other": 0.5,
        "max_p_adj": 0.05,
    },
    {
        "gene_set": "fc0_pct0.05_no_other_padj0.05",
        "min_avg_log2fc": 0.0,
        "min_pct_target": 0.05,
        "max_pct_other": 1.0,
        "max_p_adj": 0.05,
    },
    {
        "gene_set": "recommended_fc0_pct0.05_other1.0_padj0.05",
        "min_avg_log2fc": 0.0,
        "min_pct_target": 0.05,
        "max_pct_other": 1.0,
        "max_p_adj": 0.05,
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot Panel D Pearson violins for broader marker gene-set thresholds."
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
        default="results/tables/panel_d_broad_gene_set_pearson",
    )
    parser.add_argument(
        "--figures-dir",
        default="results/figures/panel_d_broad_gene_set_pearson",
    )
    parser.add_argument("--cell-types", nargs="+", default=DEFAULT_CELL_TYPES)
    parser.add_argument("--plot-conditions", nargs="+", default=["LD", "NMDA"])
    parser.add_argument("--control-label", default=None)
    parser.add_argument("--condition-key", default=None)
    parser.add_argument("--cell-type-key", default=None)
    parser.add_argument("--metric", choices=["pearson", "spearman", "cosine"], default="pearson")
    parser.add_argument("--min-genes", type=int, default=10)
    parser.add_argument("--max-genes", type=int, default=2000)
    parser.add_argument("--figure-format", default="png")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def plot_violin(
    scores: pd.DataFrame,
    cell_types: list[str],
    plot_conditions: list[str],
    gene_set: str,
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
    ax.set_ylabel(f"{metric.title()} similarity to Control centroid")
    ax.set_title(f"Panel D: LD vs NMDA Pearson fidelity\n{gene_set}")
    ax.tick_params(axis="x", labelrotation=35)
    ax.legend(title="Condition", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(figures_dir / f"panel_d_pearson_violin_{gene_set}.{fmt}", dpi=dpi, bbox_inches="tight")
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
    grid.fig.suptitle(f"Panel D Pearson fidelity by cell type: {gene_set}", y=1.05)
    grid.fig.savefig(
        figures_dir / f"panel_d_pearson_violin_facets_{gene_set}.{fmt}",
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
    markers = pd.read_csv(args.marker_rankings)

    all_selected = []
    all_marker_summary = []
    all_scores = []
    all_score_summary = []
    all_skipped = []

    for gene_set in GENE_SETS:
        selected, marker_summary = filter_markers(
            markers,
            min_avg_log2fc=gene_set["min_avg_log2fc"],
            min_pct_target=gene_set["min_pct_target"],
            max_pct_other=gene_set["max_pct_other"],
            max_p_adj=gene_set["max_p_adj"],
            min_genes=args.min_genes,
            max_genes=args.max_genes,
        )
        selected["gene_set"] = gene_set["gene_set"]
        marker_summary["gene_set"] = gene_set["gene_set"]
        marker_summary["min_avg_log2fc"] = gene_set["min_avg_log2fc"]
        marker_summary["min_pct_target"] = gene_set["min_pct_target"]
        marker_summary["max_pct_other"] = gene_set["max_pct_other"]
        marker_summary["max_p_adj"] = gene_set["max_p_adj"]

        scores, skipped = score_cells(
            expression=expression,
            var_names=var_names,
            obs=obs,
            selected_markers=selected,
            cell_types=cell_types,
            control_label=control_label,
            plot_conditions=args.plot_conditions,
            metric=args.metric,
            expression_source=expression_source,
        )
        scores["gene_set"] = gene_set["gene_set"]
        score_summary = summarize_scores(scores)
        score_summary["gene_set"] = gene_set["gene_set"]
        if not skipped.empty:
            skipped["gene_set"] = gene_set["gene_set"]

        selected.to_csv(tables_dir / f"panel_d_selected_markers_{gene_set['gene_set']}.csv", index=False)
        scores.to_csv(tables_dir / f"panel_d_pearson_scores_{gene_set['gene_set']}.csv", index=False)
        score_summary.to_csv(
            tables_dir / f"panel_d_pearson_summary_{gene_set['gene_set']}.csv",
            index=False,
        )
        plot_violin(
            scores=scores,
            cell_types=cell_types,
            plot_conditions=args.plot_conditions,
            gene_set=gene_set["gene_set"],
            metric=args.metric,
            figures_dir=figures_dir,
            dpi=args.dpi,
            fmt=args.figure_format,
        )

        all_selected.append(selected)
        all_marker_summary.append(marker_summary)
        all_scores.append(scores)
        all_score_summary.append(score_summary)
        if not skipped.empty:
            all_skipped.append(skipped)

    pd.concat(all_selected, ignore_index=True).to_csv(
        tables_dir / "panel_d_broad_selected_markers_all.csv",
        index=False,
    )
    pd.concat(all_marker_summary, ignore_index=True).to_csv(
        tables_dir / "panel_d_broad_marker_summary_all.csv",
        index=False,
    )
    pd.concat(all_scores, ignore_index=True).to_csv(
        tables_dir / "panel_d_broad_pearson_scores_all.csv",
        index=False,
    )
    pd.concat(all_score_summary, ignore_index=True).to_csv(
        tables_dir / "panel_d_broad_pearson_summary_all.csv",
        index=False,
    )
    skipped_table = pd.concat(all_skipped, ignore_index=True) if all_skipped else pd.DataFrame()
    skipped_table.to_csv(tables_dir / "panel_d_broad_skipped_cell_types.csv", index=False)

    run_params = pd.DataFrame(
        [
            {
                "input_h5ad": args.h5ad,
                "marker_rankings": args.marker_rankings,
                "condition_column": condition_column,
                "cell_type_column": cell_type_column,
                "control_label": control_label,
                "plot_conditions": ";".join(args.plot_conditions),
                "cell_types": ";".join(cell_types),
                "expression_source": expression_source,
                "metric": args.metric,
                "min_genes": args.min_genes,
                "max_genes": args.max_genes,
                "gene_sets": ";".join(item["gene_set"] for item in GENE_SETS),
            }
        ]
    )
    run_params.to_csv(tables_dir / "panel_d_broad_run_parameters.csv", index=False)

    print(tables_dir.resolve())
    print(figures_dir.resolve())
    print((tables_dir / "panel_d_broad_marker_summary_all.csv").resolve())
    print((tables_dir / "panel_d_broad_pearson_summary_all.csv").resolve())


if __name__ == "__main__":
    main()
