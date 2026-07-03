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

from fidelity_utils import load_config, normalize_labels, resolve_metadata_columns, setup_logging
from panel_d_fidelity_marker_violin import DEFAULT_CELL_TYPES, DEFAULT_H5AD


OFFTARGET_TYPES = ["MG", "MGPC", "PR precursors"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Panel E: off-target module score using top ranked MG/MGPC/PR precursor genes."
    )
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--h5ad", default=DEFAULT_H5AD)
    parser.add_argument(
        "--offtarget-rankings",
        default="results/tables/panel_e_maturity_offtarget/panel_e_offtarget_marker_rankings_all.csv",
    )
    parser.add_argument("--tables-dir", default="results/tables/panel_e_offtarget_only_top1000")
    parser.add_argument("--figures-dir", default="results/figures/panel_e_offtarget_only_top1000")
    parser.add_argument("--mature-cell-types", nargs="+", default=DEFAULT_CELL_TYPES)
    parser.add_argument("--offtarget-cell-types", nargs="+", default=OFFTARGET_TYPES)
    parser.add_argument("--plot-conditions", nargs="+", default=["Control", "LD", "NMDA"])
    parser.add_argument("--condition-key", default=None)
    parser.add_argument("--cell-type-key", default=None)
    parser.add_argument("--leiden-key", default="leiden")
    parser.add_argument("--exclude-cell-type", default=None)
    parser.add_argument("--exclude-leiden", nargs="+", default=[])
    parser.add_argument("--top-genes", type=int, default=1000)
    parser.add_argument("--require-positive-logfc", action="store_true", default=True)
    parser.add_argument("--max-p-adj", type=float, default=0.05)
    parser.add_argument("--ctrl-size", type=int, default=50)
    parser.add_argument("--n-bins", type=int, default=25)
    parser.add_argument("--random-state", type=int, default=0)
    parser.add_argument("--figure-format", default="png")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def select_top_offtarget_genes(
    rankings: pd.DataFrame,
    offtarget_types: list[str],
    gene_index: set[str],
    top_genes: int,
    max_p_adj: float,
    require_positive_logfc: bool,
) -> pd.DataFrame:
    candidates = rankings[rankings["cell_type"].isin(offtarget_types)].copy()
    candidates = candidates[candidates["gene"].astype(str).isin(gene_index)]
    candidates = candidates[candidates["p_adj"] <= max_p_adj]
    if require_positive_logfc:
        candidates = candidates[candidates["avg_log2FC"] > 0]

    candidates["gene"] = candidates["gene"].astype(str)
    candidates = candidates.sort_values(
        ["rank", "p_adj", "avg_log2FC", "pct_in_target"],
        ascending=[True, True, False, False],
    )
    selected = (
        candidates.groupby("gene", as_index=False, sort=False)
        .agg(
            source_cell_types=("cell_type", lambda x: ";".join(sorted(set(x)))),
            best_rank=("rank", "min"),
            best_avg_log2FC=("avg_log2FC", "max"),
            best_p_adj=("p_adj", "min"),
            max_pct_in_target=("pct_in_target", "max"),
            min_pct_in_other=("pct_in_other", "min"),
        )
        .sort_values(["best_rank", "best_p_adj", "best_avg_log2FC"], ascending=[True, True, False])
        .head(top_genes)
        .reset_index(drop=True)
    )
    selected.insert(0, "selected_order", range(1, selected.shape[0] + 1))
    return selected


def summarize_scores(scores: pd.DataFrame) -> pd.DataFrame:
    return (
        scores.groupby(["cell_type", "condition"], observed=False)
        .agg(
            n_cells=("offtarget_module_score", "size"),
            mean_offtarget_score=("offtarget_module_score", "mean"),
            median_offtarget_score=("offtarget_module_score", "median"),
            std_offtarget_score=("offtarget_module_score", "std"),
            n_offtarget_genes=("n_offtarget_genes", "first"),
        )
        .reset_index()
    )


def plot_violin(
    scores: pd.DataFrame,
    cell_types: list[str],
    conditions: list[str],
    figures_dir: Path,
    dpi: int,
    fmt: str,
) -> None:
    plot_data = scores.copy()
    plot_data["cell_type"] = pd.Categorical(plot_data["cell_type"], categories=cell_types, ordered=True)
    plot_data["condition"] = pd.Categorical(plot_data["condition"], categories=conditions, ordered=True)
    plot_data = plot_data.sort_values(["cell_type", "condition"])

    fig_width = max(9.0, 1.55 * len(cell_types) + 2.5)
    fig, ax = plt.subplots(figsize=(fig_width, 5.0))
    sns.violinplot(
        data=plot_data,
        x="cell_type",
        y="offtarget_module_score",
        hue="condition",
        order=cell_types,
        hue_order=conditions,
        cut=0,
        inner="quartile",
        linewidth=0.7,
        ax=ax,
    )
    ax.axhline(0, color="0.35", linestyle="--", linewidth=0.8)
    ax.set_xlabel("")
    ax.set_ylabel("Off-target module score")
    ax.set_title("Panel E: off-target score comparison")
    ax.tick_params(axis="x", labelrotation=35)
    ax.legend(title="Condition", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(figures_dir / f"panel_e_offtarget_score_violin.{fmt}", dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    grid = sns.catplot(
        data=plot_data,
        x="condition",
        y="offtarget_module_score",
        col="cell_type",
        col_order=cell_types,
        kind="violin",
        cut=0,
        inner="quartile",
        sharey=True,
        height=2.7,
        aspect=0.9,
    )
    grid.set_axis_labels("", "Off-target module score")
    grid.set_titles("{col_name}")
    for ax in grid.axes.flat:
        ax.axhline(0, color="0.35", linestyle="--", linewidth=0.8)
        ax.tick_params(axis="x", labelrotation=35)
    grid.fig.suptitle("Panel E: off-target score by cell type", y=1.05)
    grid.fig.savefig(
        figures_dir / f"panel_e_offtarget_score_violin_facets.{fmt}",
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
    if args.exclude_cell_type and args.exclude_leiden:
        obs["_leiden"] = normalize_labels(obs[args.leiden_key])
        exclude_leiden = {str(x) for x in args.exclude_leiden}
        keep_mask = ~(obs["_cell_type"].eq(args.exclude_cell_type) & obs["_leiden"].isin(exclude_leiden))
        adata = adata[keep_mask.to_numpy()].copy()
        obs = obs.loc[keep_mask].copy()
    adata.obs["_condition"] = obs["_condition"].to_numpy()
    adata.obs["_cell_type"] = obs["_cell_type"].to_numpy()

    use_raw = adata.raw is not None
    gene_index = set((adata.raw.var_names if use_raw else adata.var_names).astype(str))
    expression_source = "raw.X" if use_raw else "X"

    rankings = pd.read_csv(args.offtarget_rankings)
    selected = select_top_offtarget_genes(
        rankings=rankings,
        offtarget_types=args.offtarget_cell_types,
        gene_index=gene_index,
        top_genes=args.top_genes,
        max_p_adj=args.max_p_adj,
        require_positive_logfc=args.require_positive_logfc,
    )
    if selected.shape[0] < 2:
        raise ValueError("Fewer than 2 off-target genes selected.")
    selected.to_csv(tables_dir / "panel_e_top1000_offtarget_genes.csv", index=False)
    genes = selected["gene"].astype(str).tolist()

    sc.tl.score_genes(
        adata,
        gene_list=genes,
        score_name="panel_e_offtarget_top1000",
        ctrl_size=args.ctrl_size,
        n_bins=args.n_bins,
        random_state=args.random_state,
        use_raw=use_raw,
    )

    mature_cell_types = [ct for ct in args.mature_cell_types if ct in set(obs["_cell_type"])]
    mask = obs["_cell_type"].isin(mature_cell_types) & obs["_condition"].isin(args.plot_conditions)
    score_obs = obs.loc[mask, ["_condition", "_cell_type"]].copy()
    score_obs["offtarget_module_score"] = adata.obs.loc[mask, "panel_e_offtarget_top1000"].astype(float).to_numpy()
    score_obs = score_obs.rename(columns={"_condition": "condition", "_cell_type": "cell_type"})
    score_obs["cell_id"] = score_obs.index
    score_obs["n_offtarget_genes"] = len(genes)
    score_obs["score_method"] = "scanpy.tl.score_genes"
    score_obs["expression_source"] = expression_source
    scores = score_obs[
        [
            "cell_id",
            "cell_type",
            "condition",
            "offtarget_module_score",
            "n_offtarget_genes",
            "score_method",
            "expression_source",
        ]
    ].copy()

    summary = summarize_scores(scores)
    scores.to_csv(tables_dir / "panel_e_offtarget_scores.csv", index=False)
    summary.to_csv(tables_dir / "panel_e_offtarget_score_summary.csv", index=False)

    run_params = pd.DataFrame(
        [
            {
                "input_h5ad": args.h5ad,
                "offtarget_rankings": args.offtarget_rankings,
                "condition_column": condition_column,
                "cell_type_column": cell_type_column,
                "leiden_column": args.leiden_key,
                "excluded_cell_type": args.exclude_cell_type or "",
                "excluded_leiden": ";".join(args.exclude_leiden),
                "mature_cell_types": ";".join(mature_cell_types),
                "offtarget_cell_types": ";".join(args.offtarget_cell_types),
                "plot_conditions": ";".join(args.plot_conditions),
                "top_genes": args.top_genes,
                "selected_genes": len(genes),
                "max_p_adj": args.max_p_adj,
                "require_positive_logfc": args.require_positive_logfc,
                "score_method": "scanpy.tl.score_genes",
                "ctrl_size": args.ctrl_size,
                "n_bins": args.n_bins,
                "random_state": args.random_state,
                "expression_source": expression_source,
            }
        ]
    )
    run_params.to_csv(tables_dir / "panel_e_offtarget_run_parameters.csv", index=False)

    plot_violin(scores, mature_cell_types, args.plot_conditions, figures_dir, args.dpi, args.figure_format)

    print(tables_dir.resolve())
    print(figures_dir.resolve())
    print((tables_dir / "panel_e_offtarget_score_summary.csv").resolve())
    print((figures_dir / f"panel_e_offtarget_score_violin.{args.figure_format}").resolve())


if __name__ == "__main__":
    main()
