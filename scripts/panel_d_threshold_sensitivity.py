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


THRESHOLDS = [
    {
        "threshold_set": "baseline_fc0.5_other0.25",
        "min_avg_log2fc": 0.5,
        "min_pct_target": 0.25,
        "max_pct_other": 0.25,
    },
    {
        "threshold_set": "fc1.0_other0.25",
        "min_avg_log2fc": 1.0,
        "min_pct_target": 0.25,
        "max_pct_other": 0.25,
    },
    {
        "threshold_set": "fc0.5_other0.15",
        "min_avg_log2fc": 0.5,
        "min_pct_target": 0.25,
        "max_pct_other": 0.15,
    },
    {
        "threshold_set": "fc1.0_other0.15",
        "min_avg_log2fc": 1.0,
        "min_pct_target": 0.25,
        "max_pct_other": 0.15,
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Panel D marker-threshold sensitivity from saved marker rankings."
    )
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--h5ad", default=DEFAULT_H5AD)
    parser.add_argument(
        "--marker-rankings",
        default="results/tables/panel_d_fidelity_marker_violin/panel_d_control_marker_rankings_all.csv",
    )
    parser.add_argument(
        "--tables-dir",
        default="results/tables/panel_d_threshold_sensitivity",
    )
    parser.add_argument(
        "--figures-dir",
        default="results/figures/panel_d_threshold_sensitivity",
    )
    parser.add_argument("--cell-types", nargs="+", default=DEFAULT_CELL_TYPES)
    parser.add_argument("--plot-conditions", nargs="+", default=["LD", "NMDA"])
    parser.add_argument("--control-label", default=None)
    parser.add_argument("--condition-key", default=None)
    parser.add_argument("--cell-type-key", default=None)
    parser.add_argument("--metric", choices=["pearson", "spearman", "cosine"], default="pearson")
    parser.add_argument("--max-p-adj", type=float, default=0.05)
    parser.add_argument("--min-genes", type=int, default=10)
    parser.add_argument("--max-genes", type=int, default=300)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def summarize_condition_delta(score_summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (threshold_set, cell_type), group in score_summary.groupby(
        ["threshold_set", "cell_type"], sort=False
    ):
        by_condition = group.set_index("condition")
        if {"LD", "NMDA"}.issubset(by_condition.index):
            rows.append(
                {
                    "threshold_set": threshold_set,
                    "cell_type": cell_type,
                    "n_genes": int(by_condition["n_genes"].iloc[0]),
                    "mean_ld": float(by_condition.loc["LD", "mean_fidelity"]),
                    "mean_nmda": float(by_condition.loc["NMDA", "mean_fidelity"]),
                    "mean_nmda_minus_ld": float(
                        by_condition.loc["NMDA", "mean_fidelity"]
                        - by_condition.loc["LD", "mean_fidelity"]
                    ),
                    "median_ld": float(by_condition.loc["LD", "median_fidelity"]),
                    "median_nmda": float(by_condition.loc["NMDA", "median_fidelity"]),
                    "median_nmda_minus_ld": float(
                        by_condition.loc["NMDA", "median_fidelity"]
                        - by_condition.loc["LD", "median_fidelity"]
                    ),
                }
            )
    return pd.DataFrame(rows)


def plot_sensitivity(
    marker_counts: pd.DataFrame,
    condition_delta: pd.DataFrame,
    cell_types: list[str],
    figures_dir: Path,
    dpi: int,
) -> None:
    if not marker_counts.empty:
        counts = marker_counts.copy()
        counts["cell_type"] = pd.Categorical(counts["cell_type"], categories=cell_types, ordered=True)
        fig, ax = plt.subplots(figsize=(10.5, 4.8))
        sns.barplot(
            data=counts,
            x="cell_type",
            y="n_selected_markers",
            hue="threshold_set",
            order=cell_types,
            ax=ax,
        )
        ax.axhline(10, color="0.35", linestyle="--", linewidth=0.8)
        ax.set_xlabel("")
        ax.set_ylabel("Selected marker genes")
        ax.set_title("Panel D marker counts across threshold sets")
        ax.tick_params(axis="x", labelrotation=35)
        ax.legend(title="Threshold set", bbox_to_anchor=(1.02, 1), loc="upper left")
        fig.tight_layout()
        fig.savefig(figures_dir / "panel_d_threshold_marker_counts.png", dpi=dpi, bbox_inches="tight")
        plt.close(fig)

    if not condition_delta.empty:
        deltas = condition_delta.copy()
        deltas["cell_type"] = pd.Categorical(deltas["cell_type"], categories=cell_types, ordered=True)
        fig, ax = plt.subplots(figsize=(10.5, 4.8))
        sns.barplot(
            data=deltas,
            x="cell_type",
            y="median_nmda_minus_ld",
            hue="threshold_set",
            order=cell_types,
            ax=ax,
        )
        ax.axhline(0, color="0.2", linewidth=0.8)
        ax.set_xlabel("")
        ax.set_ylabel("Median fidelity: NMDA - LD")
        ax.set_title("Panel D LD/NMDA difference across threshold sets")
        ax.tick_params(axis="x", labelrotation=35)
        ax.legend(title="Threshold set", bbox_to_anchor=(1.02, 1), loc="upper left")
        fig.tight_layout()
        fig.savefig(figures_dir / "panel_d_threshold_median_delta.png", dpi=dpi, bbox_inches="tight")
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

    expression, var_names, expression_source = get_expression_source(adata, config)
    obs = adata.obs.copy()
    obs["_condition"] = normalize_labels(obs[condition_column])
    obs["_cell_type"] = normalize_labels(obs[cell_type_column])

    control_label = args.control_label or config.get("metadata", {}).get("control_label", "Control")
    cell_types = [ct for ct in args.cell_types if ct in set(obs["_cell_type"])]
    markers = pd.read_csv(args.marker_rankings)

    all_selected = []
    all_marker_summaries = []
    all_score_summaries = []
    all_deltas = []
    all_skipped = []

    for threshold in THRESHOLDS:
        selected, marker_summary = filter_markers(
            markers,
            min_avg_log2fc=threshold["min_avg_log2fc"],
            min_pct_target=threshold["min_pct_target"],
            max_pct_other=threshold["max_pct_other"],
            max_p_adj=args.max_p_adj,
            min_genes=args.min_genes,
            max_genes=args.max_genes,
        )
        selected["threshold_set"] = threshold["threshold_set"]
        marker_summary["threshold_set"] = threshold["threshold_set"]
        marker_summary["min_avg_log2fc"] = threshold["min_avg_log2fc"]
        marker_summary["min_pct_target"] = threshold["min_pct_target"]
        marker_summary["max_pct_other"] = threshold["max_pct_other"]
        all_selected.append(selected)
        all_marker_summaries.append(marker_summary)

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
        if not scores.empty:
            scores["threshold_set"] = threshold["threshold_set"]
            score_summary = summarize_scores(scores)
            score_summary["threshold_set"] = threshold["threshold_set"]
            all_score_summaries.append(score_summary)
            all_deltas.append(summarize_condition_delta(score_summary))
        if not skipped.empty:
            skipped["threshold_set"] = threshold["threshold_set"]
            all_skipped.append(skipped)

    selected_table = pd.concat(all_selected, ignore_index=True)
    marker_summary_table = pd.concat(all_marker_summaries, ignore_index=True)
    score_summary_table = pd.concat(all_score_summaries, ignore_index=True)
    condition_delta_table = pd.concat(all_deltas, ignore_index=True)
    skipped_table = pd.concat(all_skipped, ignore_index=True) if all_skipped else pd.DataFrame()

    selected_table.to_csv(tables_dir / "panel_d_threshold_selected_markers.csv", index=False)
    marker_summary_table.to_csv(tables_dir / "panel_d_threshold_marker_summary.csv", index=False)
    score_summary_table.to_csv(tables_dir / "panel_d_threshold_fidelity_summary.csv", index=False)
    condition_delta_table.to_csv(tables_dir / "panel_d_threshold_condition_delta.csv", index=False)
    skipped_table.to_csv(tables_dir / "panel_d_threshold_skipped_cell_types.csv", index=False)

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
                "max_p_adj": args.max_p_adj,
                "min_genes": args.min_genes,
                "max_genes": args.max_genes,
                "threshold_sets": ";".join(t["threshold_set"] for t in THRESHOLDS),
            }
        ]
    )
    run_params.to_csv(tables_dir / "panel_d_threshold_run_parameters.csv", index=False)

    plot_sensitivity(marker_summary_table, condition_delta_table, cell_types, figures_dir, args.dpi)

    print(tables_dir.resolve())
    print(figures_dir.resolve())
    print((tables_dir / "panel_d_threshold_marker_summary.csv").resolve())
    print((tables_dir / "panel_d_threshold_condition_delta.csv").resolve())


if __name__ == "__main__":
    main()
