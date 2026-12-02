"""Isolated modular test run for two genes without critique, decoy, or citations."""

from __future__ import annotations

import os

from cansar_engine import main_parallel
from modular_runner import run_list_mode


ROOT_DIR = "/Users/suorouji/Library/CloudStorage/OneDrive-InsideMDAnderson/projects/llm/cansar_agent"
OUTPUT_ROOT = os.path.join(ROOT_DIR, "results_test_two_genes_modular")

PRIMARY_ACCS = ["P00441", "P14635"]
LIST_MODE_CHUNK_ID = 9001  # dedicated test chunk label
N_RUNS = 1
MAX_WORKERS = 10

TEST_INPUT_DIR = os.path.join(os.path.dirname(__file__), "test_inputs")
TEST_PRIMARY_ACCS_CSV = os.path.join(TEST_INPUT_DIR, "two_genes_primary_accs.csv")
TEST_PRIMARY_ACCS_COL = "Primary_acc"


if __name__ == "__main__":
    os.makedirs(TEST_INPUT_DIR, exist_ok=True)
    with open(TEST_PRIMARY_ACCS_CSV, "w", encoding="utf-8") as fh:
        fh.write(f"{TEST_PRIMARY_ACCS_COL}\n")
        for acc in PRIMARY_ACCS:
            fh.write(f"{acc}\n")

    print(f"Running isolated modular test for {PRIMARY_ACCS}")
    print(f"Output root: {OUTPUT_ROOT}")

    run_list_mode(
        main_parallel=main_parallel,
        root_dir=ROOT_DIR,
        list_mode_chunk_id=LIST_MODE_CHUNK_ID,
        n_runs=N_RUNS,
        max_workers=MAX_WORKERS,
        primary_accs_csv=TEST_PRIMARY_ACCS_CSV,
        primary_accs_col=TEST_PRIMARY_ACCS_COL,
        primary_accs_extra=[],
        enable_decoy=False,
        enable_critique=False,
        enable_citations=False,
        output_root=OUTPUT_ROOT,
    )

    print("\\nTest run complete.")
