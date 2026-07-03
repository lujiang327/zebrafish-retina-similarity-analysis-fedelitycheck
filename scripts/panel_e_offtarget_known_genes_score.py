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


KNOWN_OFFTARGET_GENES = {
    "muller_glia": [
        "glula",
        "rlbp1a",
        "apoeb",
        "atp1a1b",
        "slc1a2b",
        "slc1a3a",
        "slc1a3b",
        "vim",
        "gfap",
        "fabp7a",
        "fabp7b",
        "sox2",
        "sox9b",
        "her4.1",
        "her4.2",
        "notch3",
        "id1",
        "id2a",
        "id2b",
        "cdh11",
    ],
    "reactive_mg_progenitor": [
        "ascl1a",
        "lin28a",
        "stat3",
        "mmp9",
        "mmp13a",
        "mmp13b",
        "hmgn2",
        "hmgb2b",
        "pcna",
        "mki67",
        "top2a",
        "mcm2",
        "mcm3",
        "mcm4",
        "mcm5",
        "mcm6",
        "mcm7",
        "ccnd1",
        "ccne2",
        "ccna2",
        "cdca7",
        "cenpf",
        "aurkb",
        "kif11",
        "kif23",
        "stmn1a",
        "stmn1b",
    ],
    "retinal_pr_precursor": [
        "vsx2",
        "rax",
        "rx1",
        "pax6a",
        "pax6b",
        "six3a",
        "six3b",
        "neurod1",
        "neurod4",
        "crx",
        "otx2a",
        "otx2b",
        "otx5",
        "prdm1a",
        "insm1a",
        "olig2",
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Panel E: off-target score from curated known MG/progenitor/PR precursor genes."
    )
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--h5ad", default=DEFAULT_H5AD)
    parser.add_argument("--tables-dir", default="results/tables/panel_e_offtarget_known_genes")
    parser.add_argument("--figures-dir", default="results/figures/panel_e_offtarget_known_genes")
    parser.add_argument("--mature-cell-types", nargs="+", default=DEFAULT_CELL_TYPES)
    parser.add_argument("--plot-conditions", nargs="+", default=["Control", "LD", "NMDA"])
    parser.add_argument("--condition-key", default=None)
    parser.add_argument("--cell-type-key", default=None)
    parser.add_argument("--ctrl-size", type=int, default=50)
    parser.add_argument("--n-bins", type=int, default=25)
    parser.add_argument("--random-state", type=int, default=0)
    parser.add_argument("--figure-format", default="png")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def flatten_gene_table(gene_index: set[str]) -> tuple[list[str], pd.DataFrame]:
    rows = []
    seen = set()
    used = []
    for category, genes in KNOWN_OFFTARGET_GENES.items():
        for gene in genes:
            present = gene in gene_index
            rows.append({"category": category, "gene": gene, "present_in_h5ad": present})
            if present and gene not in seen:
                seen.add(gene)
                used.append(gene)
    return used, pd.DataFrame(rows)


def summarize_scores(scores: pd.DataFrame) -> pd.DataFrame:
    return (
        scores.groupby(["cell_type", "condition"], observed=False)
        .agg(
            n_cells=("offtarget_known_gene_score", "size"),
            mean_offtarget_score=("offtarget_known_gene_score", "mean"),
            median_offtarget_score=("offtarget_known_gene_score", "median"),
            std_offtarget_score=("offtarget_known_gene_score", "std"),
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
        y="offtarget_known_gene_score",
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
    ax.set_ylabel("Known off-target module score")
    ax.set_title("Panel E: known off-target gene score")
    ax.tick_params(axis="x", labelrotation=35)
    ax.legend(title="Condition", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(figures_dir / f"panel_e_known_offtarget_score_violin.{fmt}", dpi=dpi, bbox_inches="tight")
    plt.close(fig)

    grid = sns.catplot(
        data=plot_data,
        x="condition",
        y="offtarget_known_gene_score",
        col="cell_type",
        col_order=cell_types,
        kind="violin",
        cut=0,
        inner="quartile",
        sharey=True,
        height=2.7,
        aspect=0.9,
    )
    grid.set_axis_labels("", "Known off-target module score")
    grid.set_titles("{col_name}")
    for ax in grid.axes.flat:
        ax.axhline(0, color="0.35", linestyle="--", linewidth=0.8)
        ax.tick_params(axis="x", labelrotation=35)
    grid.fig.suptitle("Panel E: known off-target score by cell type", y=1.05)
    grid.fig.savefig(
        figures_dir / f"panel_e_known_offtarget_score_violin_facets.{fmt}",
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
    gene_index = set((adata.raw.var_names if use_raw else adata.var_names).astype(str))
    expression_source = "raw.X" if use_raw else "X"

    genes, gene_table = flatten_gene_table(gene_index)
    if len(genes) < 2:
        raise ValueError("Fewer than 2 known off-target genes are present in the h5ad.")
    gene_table.to_csv(tables_dir / "panel_e_known_offtarget_gene_presence.csv", index=False)
    pd.DataFrame({"gene": genes}).to_csv(
        tables_dir / "panel_e_known_offtarget_genes_used.csv",
        index=False,
    )

    sc.tl.score_genes(
        adata,
        gene_list=genes,
        score_name="panel_e_known_offtarget",
        ctrl_size=args.ctrl_size,
        n_bins=args.n_bins,
        random_state=args.random_state,
        use_raw=use_raw,
    )

    mature_cell_types = [ct for ct in args.mature_cell_types if ct in set(obs["_cell_type"])]
    mask = obs["_cell_type"].isin(mature_cell_types) & obs["_condition"].isin(args.plot_conditions)
    score_obs = obs.loc[mask, ["_condition", "_cell_type"]].copy()
    score_obs["offtarget_known_gene_score"] = adata.obs.loc[
        mask, "panel_e_known_offtarget"
    ].astype(float).to_numpy()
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
            "offtarget_known_gene_score",
            "n_offtarget_genes",
            "score_method",
            "expression_source",
        ]
    ].copy()

    summary = summarize_scores(scores)
    scores.to_csv(tables_dir / "panel_e_known_offtarget_scores.csv", index=False)
    summary.to_csv(tables_dir / "panel_e_known_offtarget_score_summary.csv", index=False)

    run_params = pd.DataFrame(
        [
            {
                "input_h5ad": args.h5ad,
                "condition_column": condition_column,
                "cell_type_column": cell_type_column,
                "mature_cell_types": ";".join(mature_cell_types),
                "plot_conditions": ";".join(args.plot_conditions),
                "n_known_genes_requested": sum(len(v) for v in KNOWN_OFFTARGET_GENES.values()),
                "n_known_genes_used": len(genes),
                "score_method": "scanpy.tl.score_genes",
                "ctrl_size": args.ctrl_size,
                "n_bins": args.n_bins,
                "random_state": args.random_state,
                "expression_source": expression_source,
            }
        ]
    )
    run_params.to_csv(tables_dir / "panel_e_known_offtarget_run_parameters.csv", index=False)

    plot_violin(scores, mature_cell_types, args.plot_conditions, figures_dir, args.dpi, args.figure_format)

    print(tables_dir.resolve())
    print(figures_dir.resolve())
    print((tables_dir / "panel_e_known_offtarget_score_summary.csv").resolve())
    print((figures_dir / f"panel_e_known_offtarget_score_violin.{args.figure_format}").resolve())


if __name__ == "__main__":
    main()
