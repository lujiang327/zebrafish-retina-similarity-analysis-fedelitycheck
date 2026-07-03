#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RANKINGS = ROOT / "results/tables/panel_e_maturity_offtarget/panel_e_offtarget_marker_rankings_all.csv"
MANUAL_MGPC = ROOT / "results/tables/panel_e_maturity_offtarget/panel_e_manual_picked_mgpc_gene_list_TH.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build Panel E gene set from top MG DEGs and manually picked MGPC genes."
    )
    parser.add_argument("--rankings", default=str(RANKINGS))
    parser.add_argument("--manual-mgpc", default=str(MANUAL_MGPC))
    parser.add_argument("--manual-label", default="manual61")
    parser.add_argument("--out-dir", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rankings_path = Path(args.rankings)
    manual_mgpc_path = Path(args.manual_mgpc)
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / f"results/tables/panel_e_offtarget_top100_mg_{args.manual_label}_mgpc"
    out_dir.mkdir(parents=True, exist_ok=True)

    rankings = pd.read_csv(rankings_path)
    mg_top100 = rankings.loc[rankings["cell_type"].eq("MG")].sort_values("rank").head(100).copy()
    mg_top100["program_source"] = "MG_top100_DEG"
    mg_top100 = mg_top100[
        ["gene", "program_source", "cell_type", "rank", "avg_log2FC", "p_adj", "pct_in_target", "pct_in_other"]
    ]

    manual_mgpc_genes = pd.read_csv(manual_mgpc_path)["gene"].dropna().astype(str).drop_duplicates().tolist()
    mgpc_rankings = rankings.loc[rankings["cell_type"].eq("MGPC")].copy()
    manual_mgpc = pd.DataFrame({"gene": manual_mgpc_genes}).merge(
        mgpc_rankings[
            ["gene", "cell_type", "rank", "avg_log2FC", "p_adj", "pct_in_target", "pct_in_other"]
        ],
        on="gene",
        how="left",
    )
    manual_mgpc["program_source"] = "MGPC_manual_picked_TH"
    manual_mgpc = manual_mgpc[
        ["gene", "program_source", "cell_type", "rank", "avg_log2FC", "p_adj", "pct_in_target", "pct_in_other"]
    ]

    combined = pd.concat([mg_top100, manual_mgpc], ignore_index=True)
    combined["duplicate_gene"] = combined.duplicated("gene", keep=False)
    combined_dedup = combined.drop_duplicates("gene", keep="first").copy()

    prefix = f"panel_e_top100_mg_{args.manual_label}_mgpc"
    combined.to_csv(out_dir / f"{prefix}_genes_with_sources.csv", index=False)
    combined_dedup.to_csv(out_dir / f"{prefix}_genes_dedup.csv", index=False)
    combined_dedup[["gene"]].to_csv(out_dir / f"{prefix}_gene_list.csv", index=False)

    summary = pd.DataFrame(
        [
            {"metric": "MG top DEG rows", "value": len(mg_top100)},
            {"metric": "Manual-picked MGPC rows", "value": len(manual_mgpc)},
            {"metric": "Combined rows before de-duplication", "value": len(combined)},
            {"metric": "Unique genes after de-duplication", "value": len(combined_dedup)},
            {"metric": "Duplicated genes removed", "value": len(combined) - len(combined_dedup)},
        ]
    )
    summary.to_csv(out_dir / f"{prefix}_gene_set_summary.csv", index=False)

    duplicates = combined.loc[combined["duplicate_gene"], ["gene", "program_source", "cell_type", "rank"]]
    duplicates.to_csv(out_dir / f"{prefix}_duplicate_genes.csv", index=False)

    print(summary.to_string(index=False))
    if duplicates.empty:
        print("\nNo duplicated genes between MG top100 and manual-picked MGPC list.")
    else:
        print("\nDuplicated genes:")
        print(duplicates.to_string(index=False))
    print(f"\nOutput: {out_dir}")


if __name__ == "__main__":
    main()
