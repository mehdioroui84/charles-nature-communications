"""Unified entrypoint for analysis modules extracted from notebooks.

Modes:
- critical: critical agent figure from critique JSON outputs
- decoy: decoy transfer figure from CSVs or stitched summaries
- audit: decoy replacement + survivor audit over raw JSON files
"""

from __future__ import annotations

import argparse
import os


ROOT_DIR = "/Users/suorouji/Library/CloudStorage/OneDrive-InsideMDAnderson/projects/llm/cansar_agent"
DEFAULT_PRIMARY_ACCS_CSV = os.path.join(ROOT_DIR, "Data", "sampled_primary_accs.csv")
DEFAULT_PRIMARY_ACCS_COL = "Primary_acc"
DEFAULT_ERROR_MAP_PATH = os.path.join(ROOT_DIR, "Data", "error_map.json")
DEFAULT_CELL_LINES_CSV = os.path.join(ROOT_DIR, "Data", "cell_line_data_score_1-4.csv")
DEFAULT_DECOY_MAP_PATH = os.path.join(ROOT_DIR, "Data", "decoy_map_expanded_plus_celllines.json")
DEFAULT_PRIMARY_ACCS_EXTRA = [
    "P30542",
    "P00519",
    "Q9UM73",
    "Q13315",
    "P51587",
    "P38398",
    "P15391",
    "P28907",
    "P11802",
    "O96017",
    "P05093",
    "P04626",
    "P03372",
    "P07900",
    "O75874",
    "O60674",
    "P10721",
    "P08581",
    "P01116",
    "P08922",
    "Q9NYV4",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run modular analyses extracted from notebooks.")
    sub = parser.add_subparsers(dest="mode", required=True)

    p_critical = sub.add_parser("critical", help="Generate critical-agent analysis figure.")
    p_critical.add_argument(
        "--base-dir",
        default=os.path.join(ROOT_DIR, "results", "gene_summaries"),
        help="Path containing chunk_*/run_*/critiques_* directories.",
    )
    p_critical.add_argument("--runs", nargs="+", default=["run_1", "run_2", "run_3"])
    p_critical.add_argument("--primary-accs-csv", default=DEFAULT_PRIMARY_ACCS_CSV)
    p_critical.add_argument("--primary-accs-col", default=DEFAULT_PRIMARY_ACCS_COL)
    p_critical.add_argument("--extras", nargs="*", default=DEFAULT_PRIMARY_ACCS_EXTRA)
    p_critical.add_argument(
        "--save-path",
        default=os.path.join(
            ROOT_DIR,
            "results",
            "figures",
            "factcheck_combined_figure_sampled_genes.png",
        ),
    )

    p_decoy = sub.add_parser("decoy", help="Generate decoy-transfer analysis figure.")
    p_decoy.add_argument("--root-dir", default=ROOT_DIR)
    p_decoy.add_argument(
        "--source",
        choices=["stitched", "csv"],
        default="stitched",
        help="Input source: stitched JSON audit (new) or precomputed CSVs (legacy).",
    )
    p_decoy.add_argument(
        "--repair-level",
        default="repair_2",
        help="Repair level: none|repair_1|repair_2 (also accepts 1/2).",
    )
    p_decoy.add_argument(
        "--run-ids",
        nargs="+",
        type=int,
        default=[1, 2, 3],
        help="Run IDs for stitched source (maps to run_<id> folders).",
    )
    p_decoy.add_argument(
        "--chunk-id",
        type=int,
        default=9999,
        help="Chunk ID for stitched source (maps to chunk_<id>).",
    )
    p_decoy.add_argument(
        "--error-map-path",
        default=DEFAULT_DECOY_MAP_PATH,
        help="Decoy map JSON used by stitched-source auditing.",
    )
    p_decoy.add_argument(
        "--summary-csv-path",
        default=None,
        help="Optional output CSV path for stitched-source audit summary.",
    )
    p_decoy.add_argument(
        "--run-suffixes",
        nargs="+",
        default=["run1", "run2", "run3"],
        help="Run suffixes for CSV source mode.",
    )
    p_decoy.add_argument(
        "--csv-paths",
        nargs="*",
        default=None,
        help="Optional explicit decoy-transfer CSV files. Overrides run-suffix lookup in CSV mode.",
    )
    p_decoy.add_argument("--top-n", type=int, default=12)
    p_decoy.add_argument(
        "--row-filter-policy",
        choices=["legacy_positive_only", "exclude_empty_keep_zero", "all_rows"],
        default=None,
        help=(
            "Optional row filtering before plotting: "
            "legacy_positive_only drops accuracy<=0, "
            "exclude_empty_keep_zero drops only no-signal rows, "
            "all_rows keeps everything."
        ),
    )
    p_decoy.add_argument(
        "--save-path",
        default=os.path.join(
            ROOT_DIR,
            "results",
            "figures",
            "decoy_combined_figure.png",
        ),
    )

    p_audit = sub.add_parser("audit", help="Run decoy replacement + survivor audit over raw JSON files.")
    p_audit.add_argument("--raw-dir", required=True)
    p_audit.add_argument("--decoy-dir", required=True)
    p_audit.add_argument("--audit-dir", required=True)
    p_audit.add_argument("--error-map-path", default=DEFAULT_ERROR_MAP_PATH)
    p_audit.add_argument("--cell-lines-csv", default=DEFAULT_CELL_LINES_CSV)
    p_audit.add_argument("--combined-map-out", default=None)
    p_audit.add_argument("--decoy-workers", type=int, default=32)
    p_audit.add_argument("--audit-workers", type=int, default=32)
    p_audit.add_argument("--disable-rg-prefilter", action="store_true")

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.mode == "critical":
        from cansar_analysis.critical_agent import run_critical_agent_analysis

        run_critical_agent_analysis(
            base_dir=args.base_dir,
            runs=args.runs,
            primary_accs_csv=args.primary_accs_csv,
            primary_accs_col=args.primary_accs_col,
            primary_accs_extra=args.extras,
            save_path=args.save_path,
        )

    elif args.mode == "decoy":
        from cansar_analysis.decoy_transfer import run_decoy_transfer_analysis

        run_decoy_transfer_analysis(
            root_dir=args.root_dir,
            source=args.source,
            repair_level=args.repair_level,
            run_ids=args.run_ids,
            chunk_id=args.chunk_id,
            error_map_path=args.error_map_path,
            summary_csv_path=args.summary_csv_path,
            run_suffixes=args.run_suffixes,
            csv_paths=args.csv_paths,
            save_path=args.save_path,
            top_n=args.top_n,
            row_filter_policy=args.row_filter_policy,
        )

    elif args.mode == "audit":
        from cansar_analysis.decoy_audit import run_decoy_audit_pipeline

        result = run_decoy_audit_pipeline(
            raw_dir=args.raw_dir,
            decoy_dir=args.decoy_dir,
            audit_dir=args.audit_dir,
            error_map_path=args.error_map_path,
            cell_lines_csv=args.cell_lines_csv,
            write_combined_map_path=args.combined_map_out,
            use_ripgrep_prefilter=not args.disable_rg_prefilter,
            decoy_workers=args.decoy_workers,
            audit_workers=args.audit_workers,
        )
        print("\nAudit outputs:")
        print(f"- audit_csv: {result['audit_csv']}")
        print(f"- per_term_csv: {result['per_term_csv']}")
        print(f"- report_txt: {result['report_txt']}")
        print(f"- survivor_list_txt: {result['survivor_list_txt']}")

    else:
        raise ValueError(f"Invalid mode: {args.mode}")

    print("\nDone.")


if __name__ == "__main__":
    main()
