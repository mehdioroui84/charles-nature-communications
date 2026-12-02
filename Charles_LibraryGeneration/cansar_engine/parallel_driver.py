from __future__ import annotations

import concurrent.futures
import json
import os
import re
import time

from . import runtime as rt
from .decoy_utils import decoyify_templates, expand_error_map
from .gene_worker import run_one_gene


def main_parallel(
    save_to_json: bool = True,
    generate_report: bool = True,
    max_workers: int = 50,
    enable_citations: bool = False,
    enable_critique: bool = True,
    enable_decoy: bool = False,
    run_id: int | None = None,
    chunk_id: int | None = None,
    primary_accs: list[str] | None = None,
    results_root_override: str | None = None,
):
    if enable_decoy:
        error_path = os.path.join(rt.root_dir, "Data/error_map_combined.json")
        with open(error_path, "r", encoding="utf-8") as f:
            error_map = json.load(f)
        error_map = expand_error_map(error_map)
        rt.summary_templates = decoyify_templates(rt.summary_templates, error_map)
        print("DECOY MODE ENABLED")
    else:
        error_map = None
        rt.reset_summary_templates()

    results_root = results_root_override or os.path.join(rt.root_dir, "results")
    base_root = os.path.join(results_root, "gene_summaries")
    decoy_root = os.path.join(results_root, "gene_summaries_decoy")
    root_out = decoy_root if enable_decoy else base_root

    if chunk_id is None:
        raise ValueError("chunk_id must be provided")
    if run_id is None:
        raise ValueError("run_id must be provided")

    rt.RESULTS_DIR = os.path.join(root_out, f"chunk_{int(chunk_id):03d}", f"run_{int(run_id)}")
    rt.RESULTS_PDFS_DIR = rt.RESULTS_DIR
    rt.RESULTS_JSONS_DIR = rt.RESULTS_DIR
    os.makedirs(rt.RESULTS_DIR, exist_ok=True)

    if primary_accs is None:
        raise ValueError("primary_accs was None")

    primary_accs = [str(x).strip().upper() for x in primary_accs]

    if os.path.isdir(rt.RESULTS_PDFS_DIR):
        processed_accs = set()
        for fname in os.listdir(rt.RESULTS_PDFS_DIR):
            if fname.endswith(".pdf"):
                m = re.match(r"^([A-Z0-9]+)_report\\.pdf$", fname)
                if m:
                    processed_accs.add(m.group(1))
        primary_accs = [acc for acc in primary_accs if acc not in processed_accs]

    start_all = time.time()
    results = {}

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        future_to_acc = {
            ex.submit(
                run_one_gene,
                acc,
                save_to_json=save_to_json,
                generate_report=generate_report,
                error_map=error_map,
                enable_citations=enable_citations,
                enable_critique=enable_critique,
                run_id=run_id,
                chunk_id=chunk_id,
            ): acc
            for acc in primary_accs
        }
        for fut in concurrent.futures.as_completed(future_to_acc):
            try:
                acc, gene_result = fut.result()
                results[acc] = gene_result
                print(f"Finished {acc} ({gene_result['gene']})")
            except Exception as exc:
                acc = future_to_acc[fut]
                print(f"Error processing {acc}: {exc}")
                results[acc] = {"error": str(exc)}

    total = time.time() - start_all
    avg = round(total / len(primary_accs), 1) if primary_accs else 0.0
    print(f"Processed {len(primary_accs)} genes in {round(total,1)} s (avg {avg} s / gene)")
    return results
