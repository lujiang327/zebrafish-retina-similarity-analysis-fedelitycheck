#!/usr/bin/env python
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import scanpy as sc
import seaborn as sns

from fidelity_utils import (
    load_config,
    normalize_labels,
    resolve_metadata_columns,
    setup_logging,
)
from panel_d_fidelity_marker_violin import DEFAULT_CELL_TYPES, DEFAULT_H5AD


LOGGER = logging.getLogger("retina_fidelity")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Panel D companion analysis: score LD and NMDA cells with Scanpy "
            "module scores using Control-enriched marker gene sets."
        )
    )
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--h5ad", default=DEFAULT_H5AD)
    parser.add_argument(
        "--marker-genes",
        default=(
            "results/tables/panel_d_fidelity_marker_violin_fc1_other025/"
            "panel_d_control_marker_genes_selected.csv"
        ),
    )
    parser.add_argument("--tables-dir", default="results/tables/panel_d_module_score_fc1_other025")
    parser.add_argument("--figures-dir", default="results/figures/panel_d_module_score_fc1_other025")
    parser.add_argument("--cell-types", nargs="+", default=DEFAULT_CELL_TYPES)
    parser.add_argument("--plot-conditions", nargs="+", default=["LD", "NMDA"])
    parser.add_argument("--control-label", default=None)
    parser.add_argument("--condition-key", default=None)
    parser.add_argument("--cell-type-key", default=None)
    parser.add_argument("--ctrl-size", type=int, default=50)
    parser.add_argument("--n-bins", type=int, default=25)
    parser.add_argument("--random-state", type=int, default=0)
    parser.add_argument("--figure-format", default="png")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def summarize_scores(scores: pd.DataFrame) -> pd.DataFrame:
    if scores.empty:
        return pd.DataFrame()
    return (
        scores.groupby(["cell_type", "condition", "score_method", "gene_set"], observed=False)
        .agg(
            n_cells=("module_score", "size"),
            mean_module_score=("module_score", "mean"),
            median_module_score=("module_score", "median"),
            std_module_score=("module_score", "std"),
            n_genes=("n_genes", "first"),
            ctrl_size=("ctrl_size", "first"),
            n_bins=("n_bins", "first"),
        )
        .reset_index()
    )


def plot_module_scores(
    scores: pd.DataFrame,
    cell_types: list[str],
    plot_conditions: list[str],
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
        y="module_score",
        hue="condition",
        order=cell_types,
        hue_order=plot_conditions,
        cut=0,
        inner="quartile",
        linewidth=0.7,
        ax=ax,
    )
    ax.axhline(0, color="0.35", linewidth=0.8, linestyle="--")
    ax.set_xlabel("")
    ax.set_ylabel("Module score")
    ax.set_title("Panel D: LD vs NMDA Control marker module scores")
    ax.tick_params(axis="x", labelrotation=35)
    ax.legend(title="Condition", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(figures_dir / f"panel_d_module_score_violin.{fmt}", dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    grid = sns.catplot(
        data=plot_data,
        x="condition",
        y="module_score",
        col="cell_type",
        col_order=cell_types,
        kind="violin",
        cut=0,
        inner="quartile",
        sharey=True,
        height=2.7,
        aspect=0.9,
    )
    grid.set_axis_labels("", "Module score")
    grid.set_titles("{col_name}")
    for ax in grid.axes.flat:
        ax.axhline(0, color="0.35", linewidth=0.8, linestyle="--")
        ax.tick_params(axis="x", labelrotation=35)
    grid.fig.suptitle("Panel D: LD vs NMDA module scores by cell type", y=1.05)
    grid.fig.savefig(
        figures_dir / f"panel_d_module_score_violin_facets.{fmt}",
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

    obs = adata.obs.copy()
    obs["_condition"] = normalize_labels(obs[condition_column])
    obs["_cell_type"] = normalize_labels(obs[cell_type_column])
    adata.obs["_condition"] = obs["_condition"].to_numpy()
    adata.obs["_cell_type"] = obs["_cell_type"].to_numpy()

    use_raw = adata.raw is not None
    gene_index = adata.raw.var_names if use_raw else adata.var_names
    expression_source = "raw.X" if use_raw else "X"

    selected_markers = pd.read_csv(args.marker_genes)
    cell_types = [ct for ct in args.cell_types if ct in set(obs["_cell_type"])]
    missing_cell_types = [ct for ct in args.cell_types if ct not in set(obs["_cell_type"])]
    if missing_cell_types:
        LOGGER.warning("Requested cell types not found and will be skipped: %s", missing_cell_types)

    records = []
    skipped = []
    marker_summary_rows = []
    for cell_type in cell_types:
        genes = (
            selected_markers.loc[selected_markers["cell_type"] == cell_type, "gene"]
            .dropna()
            .astype(str)
            .tolist()
        )
        genes = [gene for gene in genes if gene in gene_index]
        marker_summary_rows.append(
            {
                "cell_type": cell_type,
                "n_selected_markers": len(genes),
                "selected_genes": ";".join(genes),
            }
        )
        if len(genes) < 2:
            skipped.append(
                {
                    "cell_type": cell_type,
                    "reason": "fewer than 2 selected markers in expression source",
                    "n_markers": len(genes),
                }
            )
            continue

        score_name = f"panel_d_module_{cell_type}"
        LOGGER.info("Scoring %s with %s marker genes.", cell_type, len(genes))
        sc.tl.score_genes(
            adata,
            gene_list=genes,
            score_name=score_name,
            ctrl_size=args.ctrl_size,
            n_bins=args.n_bins,
            random_state=args.random_state,
            use_raw=use_raw,
        )

        score_mask = (obs["_cell_type"] == cell_type) & obs["_condition"].isin(args.plot_conditions)
        score_obs = obs.loc[score_mask, ["_condition", "_cell_type"]].copy()
        score_obs["module_score"] = adata.obs.loc[score_mask, score_name].astype(float).to_numpy()
        for cell_id, row in score_obs.iterrows():
            records.append(
                {
                    "cell_id": cell_id,
                    "cell_type": row["_cell_type"],
                    "condition": row["_condition"],
                    "score_method": "scanpy_score_genes",
                    "gene_set": "control_enriched_markers_fc1_other025",
                    "n_genes": len(genes),
                    "module_score": row["module_score"],
                    "ctrl_size": args.ctrl_size,
                    "n_bins": args.n_bins,
                    "random_state": args.random_state,
                    "expression_source": expression_source,
                }
            )

    scores = pd.DataFrame(records)
    marker_summary = pd.DataFrame(marker_summary_rows)
    skipped_table = pd.DataFrame(skipped)
    score_summary = summarize_scores(scores)

    run_params = pd.DataFrame(
        [
            {
                "input_h5ad": args.h5ad,
                "marker_genes": args.marker_genes,
                "condition_column": condition_column,
                "cell_type_column": cell_type_column,
                "control_label": args.control_label
                or config.get("metadata", {}).get("control_label", "Control"),
                "plot_conditions": ";".join(args.plot_conditions),
                "cell_types": ";".join(cell_types),
                "expression_source": expression_source,
                "score_method": "scanpy.tl.score_genes",
                "ctrl_size": args.ctrl_size,
                "n_bins": args.n_bins,
                "random_state": args.random_state,
            }
        ]
    )

    run_params.to_csv(tables_dir / "panel_d_module_score_run_parameters.csv", index=False)
    marker_summary.to_csv(tables_dir / "panel_d_module_score_marker_summary.csv", index=False)
    scores.to_csv(tables_dir / "panel_d_module_scores.csv", index=False)
    score_summary.to_csv(tables_dir / "panel_d_module_score_summary.csv", index=False)
    skipped_table.to_csv(tables_dir / "panel_d_module_score_skipped_cell_types.csv", index=False)

    plot_module_scores(
        scores=scores,
        cell_types=cell_types,
        plot_conditions=args.plot_conditions,
        figures_dir=figures_dir,
        dpi=args.dpi,
        fmt=args.figure_format,
    )

    print(tables_dir.resolve())
    print(figures_dir.resolve())
    print((tables_dir / "panel_d_module_score_summary.csv").resolve())
    print((figures_dir / f"panel_d_module_score_violin.{args.figure_format}").resolve())


if __name__ == "__main__":
    main()
