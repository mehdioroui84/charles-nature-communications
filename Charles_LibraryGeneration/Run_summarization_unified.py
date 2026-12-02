"""Unified entrypoint for Tab_summarization workflows.

Modes:
- chunks: run one or more chunk_id groups across N runs
- list: run an explicit accession list (CSV + extras)
- missed: reprocess missing genes from manifest grouped by (chunk_id, run_id)
"""

from __future__ import annotations

import argparse
import os

from cansar_engine import main_parallel
from modular_runner import run_chunk_mode, run_list_mode, run_missed_mode


ROOT_DIR = "/Users/suorouji/Library/CloudStorage/OneDrive-InsideMDAnderson/projects/llm/cansar_agent"
DEFAULT_CHUNKS_CSV = os.path.join(ROOT_DIR, "Data", "gene_chunks_1000.csv")
DEFAULT_PRIMARY_ACCS_CSV = os.path.join(ROOT_DIR, "Data", "sampled_primary_accs.csv")
DEFAULT_PRIMARY_ACCS_COL = "Primary_acc"
DEFAULT_MISSING_MANIFEST = os.path.join(ROOT_DIR, "results", "figures", "missing_genes_manifest.csv")
DEFAULT_LIST_MODE_CHUNK_ID = 9999

DEFAULT_PRIMARY_ACCS_EXTRA = [
    "P30542", "P00519", "Q9UM73", "Q13315", "P51587", "P38398", "P15391", "P28907", "P11802", "O96017",
    "P05093", "P04626", "P03372", "P07900", "O75874", "O60674", "P10721", "P08581", "P01116", "P08922",
    "Q9NYV4",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Tab_summarization in modular modes.")
    parser.add_argument("--mode", choices=["chunks", "list", "missed"], required=True)

    parser.add_argument("--n-runs", type=int, default=3)
    parser.add_argument("--max-workers", type=int, default=50)

    parser.add_argument("--enable-decoy", action="store_true")
    parser.add_argument("--disable-critique", action="store_true")
    parser.add_argument("--enable-citations", action="store_true")
    parser.add_argument("--output-root", default=None, help="Optional output root folder (defaults to ROOT_DIR/results).")

    parser.add_argument("--chunks-csv", default=DEFAULT_CHUNKS_CSV)
    parser.add_argument("--chunk-ids", type=int, nargs="*", default=[10, 12])

    parser.add_argument("--list-mode-chunk-id", type=int, default=DEFAULT_LIST_MODE_CHUNK_ID)
    parser.add_argument("--primary-accs-csv", default=DEFAULT_PRIMARY_ACCS_CSV)
    parser.add_argument("--primary-accs-col", default=DEFAULT_PRIMARY_ACCS_COL)
    parser.add_argument("--extras", nargs="*", default=DEFAULT_PRIMARY_ACCS_EXTRA)

    parser.add_argument("--manifest-csv", default=DEFAULT_MISSING_MANIFEST)
    parser.add_argument("--only-run-ids", type=int, nargs="*")
    parser.add_argument("--only-chunk-ids", type=int, nargs="*")

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    enable_critique = not args.disable_critique

    if args.mode == "chunks":
        run_chunk_mode(
            main_parallel=main_parallel,
            root_dir=ROOT_DIR,
            chunks_csv=args.chunks_csv,
            chunk_ids_to_run=args.chunk_ids,
            n_runs=args.n_runs,
            max_workers=args.max_workers,
            enable_decoy=args.enable_decoy,
            enable_critique=enable_critique,
            enable_citations=args.enable_citations,
            output_root=args.output_root,
        )
    elif args.mode == "list":
        run_list_mode(
            main_parallel=main_parallel,
            root_dir=ROOT_DIR,
            list_mode_chunk_id=args.list_mode_chunk_id,
            n_runs=args.n_runs,
            max_workers=args.max_workers,
            primary_accs_csv=args.primary_accs_csv,
            primary_accs_col=args.primary_accs_col,
            primary_accs_extra=args.extras,
            enable_decoy=args.enable_decoy,
            enable_critique=enable_critique,
            enable_citations=args.enable_citations,
            output_root=args.output_root,
        )
    elif args.mode == "missed":
        run_missed_mode(
            main_parallel=main_parallel,
            manifest_csv=args.manifest_csv,
            max_workers=args.max_workers,
            only_run_ids=args.only_run_ids,
            only_chunk_ids=args.only_chunk_ids,
            enable_decoy=args.enable_decoy,
            enable_critique=enable_critique,
            enable_citations=args.enable_citations,
            output_root=args.output_root,
        )
    else:
        raise ValueError(f"Invalid mode: {args.mode}")

    print("\\nDone.")


if __name__ == "__main__":
    main()
