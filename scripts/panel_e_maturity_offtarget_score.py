#!/usr/bin/env python
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import anndata as ad
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import scanpy as sc
import seaborn as sns

from fidelity_utils import load_config, normalize_labels, resolve_metadata_columns, setup_logging
from panel_d_fidelity_marker_violin import (
    DEFAULT_CELL_TYPES,
    DEFAULT_H5AD,
    build_control_marker_table,
    filter_markers,
)


LOGGER = logging.getLogger("retina_fidelity")
OFFTARGET_CELL_TYPES = ["MG", "MGPC", "PR precursors"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Panel E: compare mature retinal identity against off-target "
            "progenitor/Muller/MGPC programs using module scores."
        )
    )
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--h5ad", default=DEFAULT_H5AD)
    parser.add_argument(
        "--mature-marker-genes",
        default=(
            "results/tables/panel_d_fidelity_marker_violin_fc1_other025/"
            "panel_d_control_marker_genes_selected.csv"
        ),
    )
    parser.add_argument("--tables-dir", default="results/tables/panel_e_maturity_offtarget")
    parser.add_argument("--figures-dir", default="results/figures/panel_e_maturity_offtarget")
    parser.add_argument("--mature-cell-types", nargs="+", default=DEFAULT_CELL_TYPES)
    parser.add_argument("--offtarget-cell-types", nargs="+", default=OFFTARGET_CELL_TYPES)
    parser.add_argument("--plot-conditions", nargs="+", default=["Control", "LD", "NMDA"])
    parser.add_argument("--condition-key", default=None)
    parser.add_argument("--cell-type-key", default=None)
    parser.add_argument("--rank-method", default="wilcoxon")
    parser.add_argument("--offtarget-min-avg-log2fc", type=float, default=0.5)
    parser.add_argument("--offtarget-min-pct-target", type=float, default=0.25)
    parser.add_argument("--offtarget-max-pct-other", type=float, default=0.25)
    parser.add_argument("--offtarget-max-p-adj", type=float, default=0.05)
    parser.add_argument("--offtarget-min-genes", type=int, default=10)
    parser.add_argument("--offtarget-max-genes-per-type", type=int, default=300)
    parser.add_argument("--ctrl-size", type=int, default=50)
    parser.add_argument("--n-bins", type=int, default=25)
    parser.add_argument("--random-state", type=int, default=0)
    parser.add_argument("--figure-format", default="png")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def make_marker_rankings(
    adata,
    expression,
    var_names,
    obs: pd.DataFrame,
    groups_to_rank: list[str],
    reference_pool: list[str],
    rank_method: str,
) -> pd.DataFrame:
    keep_types = set(groups_to_rank).union(reference_pool)
    keep = obs["_cell_type"].isin(keep_types).to_numpy()
    indices = keep.nonzero()[0]
    if indices.size == 0:
        raise ValueError("No cells found for off-target marker ranking.")

    marker_adata = ad.AnnData(X=expression[indices])
    marker_adata.var_names = pd.Index(var_names.astype(str))
    marker_adata.obs["_cell_type"] = obs.iloc[indices]["_cell_type"].to_numpy()

    sc.tl.rank_genes_groups(
        marker_adata,
        groupby="_cell_type",
        groups=groups_to_rank,
        reference="rest",
        method=rank_method,
        use_raw=False,
        pts=True,
        key_added="panel_e_offtarget_markers",
    )

    result = marker_adata.uns["panel_e_offtarget_markers"]
    names = pd.DataFrame(result["names"])
    logfc = pd.DataFrame(result["logfoldchanges"])
    pvals_adj = pd.DataFrame(result["pvals_adj"])
    pts = result.get("pts")
    pts_rest = result.get("pts_rest")
    rows = []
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


def selected_genes(table: pd.DataFrame, cell_type: str, gene_index) -> list[str]:
    genes = table.loc[table["cell_type"].eq(cell_type), "gene"].dropna().astype(str).tolist()
    return [gene for gene in genes if gene in gene_index]


def summarize_panel_e(scores: pd.DataFrame) -> pd.DataFrame:
    return (
        scores.groupby(["cell_type", "condition"], observed=False)
        .agg(
            n_cells=("maturity_offtarget_score", "size"),
            mean_maturity_offtarget=("maturity_offtarget_score", "mean"),
            median_maturity_offtarget=("maturity_offtarget_score", "median"),
            std_maturity_offtarget=("maturity_offtarget_score", "std"),
            mean_mature_module=("mature_module_score", "mean"),
            median_mature_module=("mature_module_score", "median"),
            mean_offtarget_module=("offtarget_module_score", "mean"),
            median_offtarget_module=("offtarget_module_score", "median"),
            n_mature_genes=("n_mature_genes", "first"),
            n_offtarget_genes=("n_offtarget_genes", "first"),
        )
        .reset_index()
    )


def plot_violin(
    scores: pd.DataFrame,
    y: str,
    ylabel: str,
    title: str,
    filename: Path,
    cell_types: list[str],
    conditions: list[str],
    dpi: int,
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
        y=y,
        hue="condition",
        order=cell_types,
        hue_order=conditions,
        cut=0,
        inner="quartile",
        linewidth=0.7,
        ax=ax,
    )
    ax.axhline(0, color="0.35", linewidth=0.8, linestyle="--")
    ax.set_xlabel("")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.tick_params(axis="x", labelrotation=35)
    ax.legend(title="Condition", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(filename, dpi=dpi, bbox_inches="tight")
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
    adata.obs["_condition"] = obs["_condition"].to_numpy()
    adata.obs["_cell_type"] = obs["_cell_type"].to_numpy()

    use_raw = adata.raw is not None
    expression = adata.raw.X if use_raw else adata.X
    var_names = adata.raw.var_names.to_numpy() if use_raw else adata.var_names.to_numpy()
    gene_index = set(var_names.astype(str))
    expression_source = "raw.X" if use_raw else "X"

    mature_cell_types = [ct for ct in args.mature_cell_types if ct in set(obs["_cell_type"])]
    offtarget_cell_types = [ct for ct in args.offtarget_cell_types if ct in set(obs["_cell_type"])]
    if not mature_cell_types:
        raise ValueError("No requested mature cell types were found.")
    if not offtarget_cell_types:
        raise ValueError("No requested off-target cell types were found.")

    mature_markers = pd.read_csv(args.mature_marker_genes)

    LOGGER.info("Ranking off-target markers for %s.", offtarget_cell_types)
    off_all = make_marker_rankings(
        adata=adata,
        expression=expression,
        var_names=var_names,
        obs=obs,
        groups_to_rank=offtarget_cell_types,
        reference_pool=mature_cell_types,
        rank_method=args.rank_method,
    )
    off_all.to_csv(tables_dir / "panel_e_offtarget_marker_rankings_all.csv", index=False)
    off_selected, off_summary = filter_markers(
        off_all,
        min_avg_log2fc=args.offtarget_min_avg_log2fc,
        min_pct_target=args.offtarget_min_pct_target,
        max_pct_other=args.offtarget_max_pct_other,
        max_p_adj=args.offtarget_max_p_adj,
        min_genes=args.offtarget_min_genes,
        max_genes=args.offtarget_max_genes_per_type,
    )
    off_selected.to_csv(tables_dir / "panel_e_offtarget_marker_genes_selected.csv", index=False)
    off_summary.to_csv(tables_dir / "panel_e_offtarget_marker_gene_summary.csv", index=False)

    off_combined_genes = sorted(set(gene for gene in off_selected["gene"].astype(str) if gene in gene_index))
    if len(off_combined_genes) < 2:
        raise ValueError("Fewer than 2 combined off-target genes selected.")

    run_params = pd.DataFrame(
        [
            {
                "input_h5ad": args.h5ad,
                "condition_column": condition_column,
                "cell_type_column": cell_type_column,
                "expression_source": expression_source,
                "mature_marker_genes": args.mature_marker_genes,
                "mature_cell_types": ";".join(mature_cell_types),
                "offtarget_cell_types": ";".join(offtarget_cell_types),
                "offtarget_min_avg_log2fc": args.offtarget_min_avg_log2fc,
                "offtarget_min_pct_target": args.offtarget_min_pct_target,
                "offtarget_max_pct_other": args.offtarget_max_pct_other,
                "offtarget_max_p_adj": args.offtarget_max_p_adj,
                "offtarget_max_genes_per_type": args.offtarget_max_genes_per_type,
                "combined_offtarget_genes": len(off_combined_genes),
                "score_method": "scanpy.tl.score_genes",
                "ctrl_size": args.ctrl_size,
                "n_bins": args.n_bins,
                "random_state": args.random_state,
                "plot_conditions": ";".join(args.plot_conditions),
            }
        ]
    )
    run_params.to_csv(tables_dir / "panel_e_run_parameters.csv", index=False)

    LOGGER.info("Scoring combined off-target program with %s genes.", len(off_combined_genes))
    sc.tl.score_genes(
        adata,
        gene_list=off_combined_genes,
        score_name="panel_e_offtarget_combined",
        ctrl_size=args.ctrl_size,
        n_bins=args.n_bins,
        random_state=args.random_state,
        use_raw=use_raw,
    )

    for off_type in offtarget_cell_types:
        genes = selected_genes(off_selected, off_type, gene_index)
        if len(genes) < 2:
            continue
        score_name = "panel_e_offtarget_" + off_type.replace(" ", "_").replace("/", "_")
        sc.tl.score_genes(
            adata,
            gene_list=genes,
            score_name=score_name,
            ctrl_size=args.ctrl_size,
            n_bins=args.n_bins,
            random_state=args.random_state,
            use_raw=use_raw,
        )

    records = []
    marker_summary_rows = []
    for cell_type in mature_cell_types:
        mature_genes = selected_genes(mature_markers, cell_type, gene_index)
        marker_summary_rows.append(
            {
                "cell_type": cell_type,
                "n_mature_genes": len(mature_genes),
                "n_offtarget_genes": len(off_combined_genes),
                "mature_genes": ";".join(mature_genes),
            }
        )
        if len(mature_genes) < 2:
            LOGGER.warning("Skipping %s: fewer than 2 mature marker genes.", cell_type)
            continue
        score_name = f"panel_e_mature_{cell_type}"
        LOGGER.info("Scoring mature %s program with %s genes.", cell_type, len(mature_genes))
        sc.tl.score_genes(
            adata,
            gene_list=mature_genes,
            score_name=score_name,
            ctrl_size=args.ctrl_size,
            n_bins=args.n_bins,
            random_state=args.random_state,
            use_raw=use_raw,
        )

        mask = obs["_cell_type"].eq(cell_type) & obs["_condition"].isin(args.plot_conditions)
        selected_obs = obs.loc[mask, ["_condition", "_cell_type"]]
        for cell_id, row in selected_obs.iterrows():
            mature_score = float(adata.obs.at[cell_id, score_name])
            off_score = float(adata.obs.at[cell_id, "panel_e_offtarget_combined"])
            records.append(
                {
                    "cell_id": cell_id,
                    "cell_type": row["_cell_type"],
                    "condition": row["_condition"],
                    "mature_module_score": mature_score,
                    "offtarget_module_score": off_score,
                    "maturity_offtarget_score": mature_score - off_score,
                    "n_mature_genes": len(mature_genes),
                    "n_offtarget_genes": len(off_combined_genes),
                    "score_method": "scanpy.tl.score_genes",
                    "expression_source": expression_source,
                }
            )

    marker_summary = pd.DataFrame(marker_summary_rows)
    scores = pd.DataFrame(records)
    summary = summarize_panel_e(scores)

    marker_summary.to_csv(tables_dir / "panel_e_mature_marker_gene_summary.csv", index=False)
    scores.to_csv(tables_dir / "panel_e_maturity_offtarget_scores.csv", index=False)
    summary.to_csv(tables_dir / "panel_e_maturity_offtarget_summary.csv", index=False)

    plot_violin(
        scores=scores,
        y="maturity_offtarget_score",
        ylabel="Mature module score - off-target module score",
        title="Panel E: maturity/off-target score comparison",
        filename=figures_dir / f"panel_e_maturity_minus_offtarget_violin.{args.figure_format}",
        cell_types=mature_cell_types,
        conditions=args.plot_conditions,
        dpi=args.dpi,
    )
    plot_violin(
        scores=scores,
        y="mature_module_score",
        ylabel="Mature marker module score",
        title="Panel E component: mature marker program",
        filename=figures_dir / f"panel_e_mature_module_violin.{args.figure_format}",
        cell_types=mature_cell_types,
        conditions=args.plot_conditions,
        dpi=args.dpi,
    )
    plot_violin(
        scores=scores,
        y="offtarget_module_score",
        ylabel="Off-target module score",
        title="Panel E component: MG/MGPC/PR precursor program",
        filename=figures_dir / f"panel_e_offtarget_module_violin.{args.figure_format}",
        cell_types=mature_cell_types,
        conditions=args.plot_conditions,
        dpi=args.dpi,
    )

    print(tables_dir.resolve())
    print(figures_dir.resolve())
    print((tables_dir / "panel_e_maturity_offtarget_summary.csv").resolve())
    print((figures_dir / f"panel_e_maturity_minus_offtarget_violin.{args.figure_format}").resolve())


if __name__ == "__main__":
    main()
