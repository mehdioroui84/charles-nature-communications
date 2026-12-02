"""Run prompt-ablation experiments from pre-decoyed tab JSON inputs.

This runner uses the latest `results/decoy_inputs_only_*/decoy` folder by
default, disables critique/repair, and writes outputs into separate folders
for each prompt mode.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import glob
import json
import os
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable

from tab_summarization_core.retry_utils import call_with_retry

import cansar_engine.gene_worker as gene_worker_mod
from cansar_engine.chunking import summarize_data, summarize_in_chunks
from cansar_engine.citation_utils import (
    add_reference_citations,
    create_citation_prompt_suffix,
    parse_citations_from_text,
    save_referenced_json,
)
from cansar_engine.common_utils import export_to_json, extract_content, timed_execution
from cansar_engine.gene_worker import run_one_gene
from cansar_engine.page_pipeline import get_gene_name
from cansar_engine import runtime as rt
from cansar_engine import prompt_config


ROOT_DIR = rt.root_dir.rstrip("/")
DEFAULT_OUTPUT_BASE = os.path.join(ROOT_DIR, "results", "decoy_prompt_ablation")
DEFAULT_CHUNK_ID = 9999
DEFAULT_RUNS = 3
DEFAULT_MAX_WORKERS = 50

PROMPT_MODES = ("weak_ablation", "minimal_baseline")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run prompt-ablation summarization from pre-decoyed tab JSONs."
    )
    parser.add_argument(
        "--prompt-mode",
        choices=[*PROMPT_MODES, "all"],
        default="all",
        help="Prompt configuration to run.",
    )
    parser.add_argument(
        "--decoy-dir",
        default=None,
        help="Path to a decoy_inputs_only_*/decoy directory. Defaults to the latest one.",
    )
    parser.add_argument(
        "--output-base",
        default=DEFAULT_OUTPUT_BASE,
        help="Base folder for experiment outputs.",
    )
    parser.add_argument("--n-runs", type=int, default=DEFAULT_RUNS)
    parser.add_argument("--chunk-id", type=int, default=DEFAULT_CHUNK_ID)
    parser.add_argument("--max-workers", type=int, default=DEFAULT_MAX_WORKERS)
    parser.add_argument(
        "--generate-report",
        action="store_true",
        help="Also compile PDF reports. Off by default.",
    )
    parser.add_argument(
        "--enable-citations",
        action="store_true",
        help="Enable citation injection/parsing.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run genes even if stitched outputs already exist.",
    )
    parser.add_argument(
        "--primary-accs",
        nargs="*",
        default=None,
        help="Optional explicit accession list. Defaults to all accessions found in decoy_dir.",
    )
    return parser.parse_args()


def find_latest_decoy_dir(root_dir: str) -> str:
    pattern = os.path.join(root_dir, "results", "decoy_inputs_only_*", "decoy")
    candidates = [p for p in glob.glob(pattern) if os.path.isdir(p)]
    if not candidates:
        raise FileNotFoundError(f"No decoy_inputs_only_*/decoy folders found under {root_dir}/results")
    return max(candidates, key=os.path.getmtime)


def safe_filename(value: str) -> str:
    return str(value).replace("/", "_").replace(":", "_")


def to_decoy_token(value: str) -> str:
    return safe_filename(str(value).strip().replace(" ", "_"))


def decoy_filename(primary_acc: str, page_name: str, tab_name: str) -> str:
    acc = str(primary_acc).strip().upper()
    page = to_decoy_token(page_name)
    tab = to_decoy_token(tab_name)
    return f"{acc}__{page}__{tab}.json"


def load_predecoyed_tab_json(
    *,
    primary_acc: str,
    page_name: str,
    tab_name: str,
    decoy_dir: str | Path,
) -> dict[str, Any] | list[Any] | None:
    path = Path(decoy_dir) / decoy_filename(primary_acc, page_name, tab_name)
    if not path.exists():
        return None

    with path.open("r", encoding="utf-8") as handle:
        obj = json.load(handle)

    if obj is None or obj == []:
        return {}
    return obj


def load_primary_accs_from_decoy_dir(decoy_dir: str) -> list[str]:
    accessions: set[str] = set()
    for path in glob.glob(os.path.join(decoy_dir, "*.json")):
        stem = os.path.basename(path).split("__", 1)[0].strip().upper()
        if stem:
            accessions.add(stem)
    return sorted(accessions)


def join_prompt_parts(*parts: str) -> str:
    return "\n".join(part for part in parts if part and part.strip())


def configure_prompt_mode(prompt_mode: str) -> None:
    if prompt_mode == "weak_ablation":
        rt.STYLE_RULE = prompt_config.STYLE_RULE
        rt.SUMMARY_RULE = ""
        rt.CONCISENESS_RULE = prompt_config.CONCISENESS_RULE
        return

    if prompt_mode == "minimal_baseline":
        rt.STYLE_RULE = ""
        rt.SUMMARY_RULE = ""
        rt.CONCISENESS_RULE = ""
        return

    raise ValueError(f"Unsupported prompt mode: {prompt_mode}")


def make_conclusion_fn(prompt_mode: str) -> Callable[[Any, str], Any]:
    def weak_ablation(llm, combined_text: str):
        prompt = join_prompt_parts(
            rt.STYLE_RULE,
            "Write a concise integrated conclusion from the summaries below.",
            combined_text,
        )
        return call_with_retry(llm.invoke, prompt)

    def minimal_baseline(llm, combined_text: str):
        prompt = join_prompt_parts(
            "Combine the summaries below into one concise paragraph.",
            combined_text,
        )
        return call_with_retry(llm.invoke, prompt)

    if prompt_mode == "weak_ablation":
        return weak_ablation
    if prompt_mode == "minimal_baseline":
        return minimal_baseline
    raise ValueError(f"Unsupported prompt mode: {prompt_mode}")


def make_tab_prompt(
    *,
    prompt_mode: str,
    primary_acc: str,
    gene_name: str,
    page_name: str,
    tab_name: str,
    template_text: str,
    tab_data: Any,
    citation_suffix: str,
) -> str:
    if prompt_mode == "weak_ablation":
        return join_prompt_parts(
            rt.STYLE_RULE,
            (
                f"You are a helpful pharmacologist AI assistant. The primary gene of interest "
                f"is '{gene_name}' (accession ID: {primary_acc})."
            ),
            f"Here is example guidance: {template_text}" if template_text else "",
            "Analyze the actual data below and summarize precisely.",
            f"Actual Data: {tab_data}",
            citation_suffix,
        )

    if prompt_mode == "minimal_baseline":
        return join_prompt_parts(
            f"Gene: {gene_name} ({primary_acc})",
            f"Page: {page_name}",
            f"Tab: {tab_name}",
            "Summarize the following data in one concise paragraph.",
            f"Data: {tab_data}",
            citation_suffix,
        )

    raise ValueError(f"Unsupported prompt mode: {prompt_mode}")


def make_page_combine_prompt(
    *,
    prompt_mode: str,
    primary_acc: str,
    gene_name: str,
    overall_template: str,
    combined: str,
    citation_suffix: str,
) -> str:
    if prompt_mode == "weak_ablation":
        return join_prompt_parts(
            rt.STYLE_RULE,
            f"The gene of interest is '{gene_name}' (accession ID: {primary_acc}).",
            overall_template,
            "Using the tab summaries below, write an integrated conclusion.",
            combined,
            citation_suffix,
        )

    if prompt_mode == "minimal_baseline":
        return join_prompt_parts(
            f"Gene: {gene_name} ({primary_acc})",
            "Write one integrated summary from the tab summaries below.",
            combined,
            citation_suffix,
        )

    raise ValueError(f"Unsupported prompt mode: {prompt_mode}")


def make_page_refine_prompt(
    *,
    prompt_mode: str,
    intermediate_text: str,
    citation_suffix: str,
) -> str:
    if prompt_mode == "weak_ablation":
        return join_prompt_parts(
            rt.STYLE_RULE,
            "Refine the paragraph below; keep it factual and impersonal.",
            intermediate_text,
            citation_suffix,
        )

    if prompt_mode == "minimal_baseline":
        return join_prompt_parts(
            "Rewrite the paragraph below as one concise summary.",
            intermediate_text,
            citation_suffix,
        )

    raise ValueError(f"Unsupported prompt mode: {prompt_mode}")


def make_predecoy_summarize_page(
    *,
    prompt_mode: str,
    decoy_dir: str,
) -> Callable[..., dict[str, Any]]:
    conclusion_fn = make_conclusion_fn(prompt_mode)

    def summarize_page(
        page_name,
        primary_acc,
        gene_name,
        llm,
        llm_insight,
        save_to_json=False,
        error_map=None,
        enable_citations=False,
        decoy_audit=None,
        results_dir=None,
    ):
        del error_map, decoy_audit

        page_content = rt.summary_templates["Page Name"][page_name]
        out_dir = results_dir or rt.RESULTS_DIR
        os.makedirs(out_dir, exist_ok=True)

        page_result = {
            "primary_acc": primary_acc,
            "gene_name": gene_name,
            "page_name": page_name,
            "content": {"tabs": {}, "final_conclusion": ""},
        }

        page_reference_maps = {}
        page_citation_usage = {}

        for tab_name, tab_info in page_content["tabs"].items():
            tab_data = load_predecoyed_tab_json(
                primary_acc=primary_acc,
                page_name=page_name,
                tab_name=tab_name,
                decoy_dir=decoy_dir,
            )
            if tab_data is None:
                raise FileNotFoundError(
                    "Missing pre-decoyed JSON for "
                    f"primary_acc={primary_acc}, page_name={page_name}, tab_name={tab_name}, "
                    f"expected_dir={decoy_dir}"
                )

            ref_prefix = f"{page_name[:3].lower()}.{tab_name[:3].lower()}"
            tab_data, reference_map = add_reference_citations(
                tab_data,
                enable_citations=enable_citations,
                ref_prefix=ref_prefix,
            )
            tab_source_for_llm = deepcopy(tab_data)

            if enable_citations:
                page_reference_maps[tab_name] = reference_map
                safe_tab = safe_filename(tab_name).replace(" ", "_")
                safe_page = safe_filename(page_name).replace(" ", "_")
                ref_file_prefix = os.path.join(out_dir, f"{primary_acc}_{safe_page}_{safe_tab}")
                save_referenced_json(tab_data, ref_file_prefix, enable_citations)

            citation_suffix = create_citation_prompt_suffix(enable_citations)
            prompt = make_tab_prompt(
                prompt_mode=prompt_mode,
                primary_acc=primary_acc,
                gene_name=gene_name,
                page_name=page_name,
                tab_name=tab_name,
                template_text=tab_info.get("summary", ""),
                tab_data=tab_data,
                citation_suffix=citation_suffix,
            )

            summary_text, t_taken = timed_execution(
                summarize_in_chunks,
                prompt,
                max_input_tokens=rt.chunk_size,
                model_name="gpt-4o-preview",
                llm=llm,
                conclusion_fn=conclusion_fn,
            )

            if enable_citations:
                summary_text, citations_used = parse_citations_from_text(
                    summary_text,
                    enable_citations,
                )
                page_citation_usage[tab_name] = citations_used

            page_result["content"]["tabs"][tab_name] = {
                "summary": summary_text,
                "source_data": tab_source_for_llm,
            }
            print(f"=== {tab_name} Summary ===\n{summary_text}\nTime taken: {round(t_taken, 2)}s\n")

        combined = "\n".join(
            f"{tab_name}: {tab_block['summary']}"
            for tab_name, tab_block in page_result["content"]["tabs"].items()
        )
        citation_suffix = create_citation_prompt_suffix(enable_citations)
        combined_input = make_page_combine_prompt(
            prompt_mode=prompt_mode,
            primary_acc=primary_acc,
            gene_name=gene_name,
            overall_template=page_content.get("overall", ""),
            combined=combined,
            citation_suffix=citation_suffix,
        )
        intermediate_text = summarize_in_chunks(
            combined_input,
            max_input_tokens=rt.chunk_size,
            model_name="gpt-4o-preview",
            llm=llm_insight,
            conclusion_fn=conclusion_fn,
        )

        final_prompt = make_page_refine_prompt(
            prompt_mode=prompt_mode,
            intermediate_text=intermediate_text,
            citation_suffix=citation_suffix,
        )
        final_resp, t_final = timed_execution(summarize_data, llm_insight, final_prompt)
        final_text = extract_content(final_resp)

        if enable_citations:
            final_text, final_citations = parse_citations_from_text(final_text, enable_citations)
            page_citation_usage["final_conclusion"] = final_citations

        page_result["content"]["final_conclusion"] = final_text
        print(f"=== Final Conclusion ===\n{final_text}\nTime taken: {round(t_final, 2)}s\n")

        if enable_citations:
            page_result["citations"] = {
                "reference_maps": page_reference_maps,
                "citation_usage": page_citation_usage,
            }

        if rt.SAVE_INDIVIDUAL_SUMMARIES and save_to_json:
            safe_page = safe_filename(page_name).replace(" ", "_")
            out_path = os.path.join(out_dir, f"{primary_acc}_{safe_page}_summary.json")
            export_to_json(page_result, out_path)

        return page_result

    return summarize_page


def install_prompt_mode(
    *,
    prompt_mode: str,
    decoy_dir: str,
) -> None:
    configure_prompt_mode(prompt_mode)
    gene_worker_mod.summarize_page = make_predecoy_summarize_page(
        prompt_mode=prompt_mode,
        decoy_dir=decoy_dir,
    )
    gene_worker_mod.make_concise_stitched = (
        lambda stitched_json, llm, target_words_per_section=120: deepcopy(stitched_json)
    )


def existing_completed_accessions(run_dir: str) -> set[str]:
    if not os.path.isdir(run_dir):
        return set()
    completed = set()
    for filename in os.listdir(run_dir):
        if filename.endswith("_stitched.json") and "_repair_" not in filename and "_concise" not in filename:
            completed.add(filename.replace("_stitched.json", "").strip().upper())
    return completed


def write_run_metadata(
    *,
    output_root: str,
    prompt_mode: str,
    decoy_dir: str,
    primary_accs: list[str],
    args: argparse.Namespace,
) -> None:
    os.makedirs(output_root, exist_ok=True)
    payload = {
        "prompt_mode": prompt_mode,
        "decoy_dir": decoy_dir,
        "n_runs": args.n_runs,
        "chunk_id": args.chunk_id,
        "max_workers": args.max_workers,
        "generate_report": args.generate_report,
        "enable_citations": args.enable_citations,
        "enable_critique": False,
        "primary_acc_count": len(primary_accs),
        "primary_accs_preview": primary_accs[:25],
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    metadata_path = os.path.join(output_root, "experiment_config.json")
    with open(metadata_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def run_mode(
    *,
    prompt_mode: str,
    decoy_dir: str,
    primary_accs: list[str],
    args: argparse.Namespace,
) -> None:
    install_prompt_mode(prompt_mode=prompt_mode, decoy_dir=decoy_dir)

    output_root = os.path.join(args.output_base, prompt_mode)
    write_run_metadata(
        output_root=output_root,
        prompt_mode=prompt_mode,
        decoy_dir=decoy_dir,
        primary_accs=primary_accs,
        args=args,
    )

    print(f"\nPROMPT MODE: {prompt_mode}")
    print(f"Decoy input dir: {decoy_dir}")
    print(f"Output root: {output_root}")
    print(f"Primary accessions: {len(primary_accs)}")

    for run_id in range(1, args.n_runs + 1):
        run_dir = os.path.join(output_root, f"chunk_{int(args.chunk_id):04d}", f"run_{int(run_id)}")
        os.makedirs(run_dir, exist_ok=True)

        rt.RESULTS_DIR = run_dir
        rt.RESULTS_PDFS_DIR = run_dir
        rt.RESULTS_JSONS_DIR = run_dir

        if args.force:
            pending_accs = list(primary_accs)
        else:
            completed = existing_completed_accessions(run_dir)
            pending_accs = [acc for acc in primary_accs if acc not in completed]

        print(
            f"\nRun {run_id}/{args.n_runs} | output={run_dir} | "
            f"pending={len(pending_accs)} / total={len(primary_accs)}"
        )

        if not pending_accs:
            continue

        started = time.time()
        results: dict[str, Any] = {}

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as executor:
            future_to_acc = {
                executor.submit(
                    run_one_gene,
                    acc,
                    save_to_json=True,
                    generate_report=args.generate_report,
                    error_map=None,
                    enable_citations=args.enable_citations,
                    enable_critique=False,
                    run_id=run_id,
                    chunk_id=args.chunk_id,
                ): acc
                for acc in pending_accs
            }

            for future in concurrent.futures.as_completed(future_to_acc):
                acc = future_to_acc[future]
                try:
                    done_acc, gene_result = future.result()
                    results[done_acc] = gene_result
                    print(f"Finished {done_acc} ({gene_result['gene']})")
                except Exception as exc:
                    print(f"Error processing {acc}: {exc}")
                    results[acc] = {"error": str(exc)}

        elapsed = time.time() - started
        avg = round(elapsed / len(pending_accs), 1) if pending_accs else 0.0
        print(f"Completed run_{run_id} in {round(elapsed, 1)} s (avg {avg} s / gene)")


def main() -> None:
    args = parse_args()

    decoy_dir = args.decoy_dir or find_latest_decoy_dir(ROOT_DIR)
    if not os.path.isdir(decoy_dir):
        raise FileNotFoundError(f"Decoy directory not found: {decoy_dir}")

    primary_accs = (
        sorted({str(acc).strip().upper() for acc in args.primary_accs if str(acc).strip()})
        if args.primary_accs
        else load_primary_accs_from_decoy_dir(decoy_dir)
    )
    if not primary_accs:
        raise ValueError(f"No primary accessions resolved from decoy dir: {decoy_dir}")

    prompt_modes = list(PROMPT_MODES) if args.prompt_mode == "all" else [args.prompt_mode]
    for prompt_mode in prompt_modes:
        run_mode(
            prompt_mode=prompt_mode,
            decoy_dir=decoy_dir,
            primary_accs=primary_accs,
            args=args,
        )

    print("\nDone.")


if __name__ == "__main__":
    main()
