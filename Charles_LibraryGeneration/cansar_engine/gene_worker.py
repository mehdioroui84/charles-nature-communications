from __future__ import annotations

import os

from tab_summarization_core.llm_clients import openai_llm_41_mini

from . import runtime as rt
from .adapters import critique_then_repair_tab, generate_latex_report, compile_pdf
from .citation_utils import add_reference_citations, parse_citations_from_text, save_citation_report, save_referenced_json
from .common_utils import export_to_json, stitch_from_memory
from .io_utils import append_rows_to_csv, write_decoy_audit_rows_pd
from .page_pipeline import get_gene_name, summarize_page


def make_concise_stitched(stitched_json: dict, llm, target_words_per_section: int = 120) -> dict:
    from copy import deepcopy
    from .chunking import summarize_data
    from .common_utils import extract_content, timed_execution

    concise = deepcopy(stitched_json)

    def rewrite_text(text, key=""):
        if not isinstance(text, str):
            return text
        stripped = text.strip()
        if not stripped or len(stripped) < 50:
            return text

        if key == "overall_insight":
            prompt = (
                rt.STYLE_RULE
                + "\n"
                + rt.CONCISENESS_RULE
                + "\n"
                + "Rewrite the text below as a single abstract-style paragraph summarizing the gene, using ONLY the information present in the original text. Keep the abstract roughly around ~200 words."
                + "\n\n"
                + f"Original text:\n{stripped}"
            )
        else:
            prompt = (
                rt.STYLE_RULE
                + "\n"
                + rt.CONCISENESS_RULE
                + "\n"
                + "Rewrite the paragraph below into a concise, expert-level summary. Keep the most important patterns and insights. Avoid long exhaustive lists. Do not add new facts."
                + "\n\n"
                + f"Original paragraph:\n{stripped}"
            )

        try:
            resp, _ = timed_execution(summarize_data, llm, prompt)
            return extract_content(resp)
        except Exception:
            return text

    if "overall_insight" in concise:
        concise["overall_insight"] = rewrite_text(concise["overall_insight"], key="overall_insight")

    sections = concise.get("sections", {})
    if isinstance(sections, dict):
        for _, section_data in sections.items():
            if not isinstance(section_data, dict):
                continue
            if "overall_conclusion" in section_data:
                section_data["overall_conclusion"] = rewrite_text(section_data["overall_conclusion"], key="overall_conclusion")
            subsections = section_data.get("subsections", {})
            if isinstance(subsections, dict):
                for sub_name, sub_text in subsections.items():
                    subsections[sub_name] = rewrite_text(sub_text, key=sub_name)

    return concise


def run_one_gene(primary_acc: str, save_to_json: bool = True, generate_report: bool = True, error_map: dict = None, enable_citations: bool = False, enable_critique: bool = True, run_id: int | None = None, chunk_id: int | None = None):
    decoy_audit = {}
    gene_name = get_gene_name(primary_acc, rt.uniprot_df)

    llm_page = openai_llm_41_mini()
    llm_insight = openai_llm_41_mini()
    llm_pdf = openai_llm_41_mini()

    page_finals, all_pages = [], {}
    all_reference_maps = {}
    all_citation_usage = {}

    pages = ["Mutations", "Ligandability", "Signalling", "Disease Types", "Experimental Tools", "Features", "Chemistry"]

    for pg in pages:
        res = summarize_page(
            page_name=pg,
            primary_acc=primary_acc,
            gene_name=gene_name,
            llm=llm_page,
            llm_insight=llm_insight,
            save_to_json=save_to_json,
            error_map=error_map,
            enable_citations=enable_citations,
            decoy_audit=decoy_audit,
        )
        all_pages[pg] = res
        page_finals.append(f"{pg}: {res['content']['final_conclusion']}")
        if enable_citations and "citations" in res:
            all_reference_maps[pg] = res["citations"]["reference_maps"]
            all_citation_usage[pg] = res["citations"]["citation_usage"]

    from .chunking import summarize_data
    from .common_utils import extract_content, timed_execution
    from .citation_utils import create_citation_prompt_suffix

    combined_pages = "\n".join(page_finals)
    citation_suffix = create_citation_prompt_suffix(enable_citations)
    insight_prompt = (
        "Start directly with the integrated scientific summary. Do NOT begin with phrases like 'Here is'. "
        + rt.STYLE_RULE
        + "\n"
        + rt.SUMMARY_RULE
        + "\n"
        + f"The gene of interest is '{gene_name}'.\n\n"
        + f"{combined_pages}"
        + citation_suffix
    )

    resp, _ = timed_execution(summarize_data, llm_insight, insight_prompt)
    overall_txt = extract_content(resp)

    if enable_citations:
        overall_txt, overall_citations = parse_citations_from_text(overall_txt, enable_citations)
        all_citation_usage["overall_insight"] = overall_citations

    if rt.SAVE_INDIVIDUAL_SUMMARIES and save_to_json:
        export_to_json(
            {"primary_acc": primary_acc, "gene_name": gene_name, "final_overall_insight": overall_txt},
            os.path.join(rt.RESULTS_DIR, f"{primary_acc}_overall_insight.json"),
        )

    stitched_json = stitch_from_memory(primary_acc, gene_name, all_pages, overall_txt)
    stitched_path = os.path.join(rt.RESULTS_JSONS_DIR, f"{primary_acc}_stitched.json")
    export_to_json(stitched_json, stitched_path)
    print(f"Stitched summary saved: {stitched_path}")

    try:
        concise_stitched = make_concise_stitched(stitched_json, llm_insight)
        concise_path = os.path.join(rt.RESULTS_JSONS_DIR, f"{primary_acc}_stitched_concise.json")
        export_to_json(concise_stitched, concise_path)
        print(f"Concise stitched summary saved: {concise_path}")
    except Exception as exc:
        print(f"[WARN] Failed to create concise stitched JSON for {primary_acc}: {exc}")

    per_run_results = {}
    per_run_summaries = {}
    if enable_critique and stitched_json is not None:
        critique_llm = openai_llm_41_mini()
        critique_results = {}
        section_histories = {}

        for page_name, page_data in all_pages.items():
            content = page_data.get("content", {})
            for tab_name, tab_data in content.get("tabs", {}).items():
                summary_text = tab_data.get("summary", "")
                source_json = tab_data.get("source_data", {})
                section_key = f"{page_name}.{tab_name}"

                try:
                    repaired_summary, final_result, history, summary_history = critique_then_repair_tab(
                        summary_text=summary_text,
                        source_json=source_json,
                        critique_llm=critique_llm,
                        repair_llm=critique_llm,
                        max_repairs=rt.MAX_REPAIRS,
                    )
                    tab_data["summary"] = repaired_summary
                    critique_results[section_key] = final_result
                    section_histories[section_key] = history
                    for run_idx, run_res in enumerate(history):
                        per_run_results.setdefault(run_idx, {})
                        per_run_results[run_idx][section_key] = run_res
                    for run_idx, txt in enumerate(summary_history):
                        per_run_summaries.setdefault(run_idx, {})
                        per_run_summaries[run_idx][section_key] = txt
                except Exception as exc:
                    err_res = {"status": "FAIL", "reason": f"Critique/repair error: {exc}"}
                    critique_results[section_key] = err_res
                    section_histories[section_key] = [err_res]
                    per_run_results.setdefault(0, {})
                    per_run_results[0][section_key] = err_res

        base_dir = os.path.join(rt.RESULTS_DIR, f"critiques_{rt.RUN_DATE}")
        os.makedirs(base_dir, exist_ok=True)
        base_name = f"{primary_acc}_{gene_name.replace(' ', '_')}"
        sections = sorted(section_histories.keys())

        def _carry_forward(stage_results, run_idx, section_key):
            r0 = stage_results.get(0, {}).get(section_key, {"status": "FAIL", "reason": "missing"})
            r1 = stage_results.get(1, {}).get(section_key)
            r2 = stage_results.get(2, {}).get(section_key)
            if run_idx == 0:
                return r0
            if run_idx == 1:
                return r0 if r0.get("status") == "PASS" else (r1 if r1 is not None else r0)
            st1 = r0 if r0.get("status") == "PASS" else (r1 if r1 is not None else r0)
            return st1 if st1.get("status") == "PASS" else (r2 if r2 is not None else st1)

        max_stage_present = min(rt.MAX_REPAIRS, max(per_run_results.keys(), default=0))
        for stage_idx in range(0, max_stage_present + 1):
            out_path = os.path.join(base_dir, f"{base_name}_critique.json" if stage_idx == 0 else f"{base_name}_critique_repaired{stage_idx}.json")
            snapshot = {s: _carry_forward(per_run_results, stage_idx, s) for s in sections}
            export_to_json({"gene": gene_name, "primary_acc": primary_acc, "stage": stage_idx, "results": snapshot}, out_path)

        all_sections = sorted(section_histories.keys())
        total_sections = len(all_sections)

        def stage_status(section_key, stage_idx):
            hist = section_histories.get(section_key, [])
            run0 = hist[0] if len(hist) > 0 else {"status": "FAIL", "reason": "missing"}
            run1 = hist[1] if len(hist) > 1 else None
            run2 = hist[2] if len(hist) > 2 else None
            if stage_idx == 0:
                return run0
            if stage_idx == 1:
                return run0 if run0.get("status") == "PASS" else (run1 if run1 is not None else run0)
            st1 = run0 if run0.get("status") == "PASS" else (run1 if run1 is not None else run0)
            return st1 if st1.get("status") == "PASS" else (run2 if run2 is not None else st1)

        rows = []
        for stage_idx in range(0, rt.MAX_REPAIRS + 1):
            failed_sections, failure_reasons, passed = [], [], 0
            for s in all_sections:
                res = stage_status(s, stage_idx)
                if res.get("status") == "PASS":
                    passed += 1
                else:
                    failed_sections.append(s)
                    failure_reasons.append(f"{s}: {res.get('reason','')}")
            accuracy_percent = round((passed / total_sections) * 100, 1) if total_sections else 0.0
            rows.append({
                "primary_acc": primary_acc,
                "gene_name": gene_name,
                "run": stage_idx,
                "accuracy_percent": accuracy_percent,
                "failed_sections": "; ".join(failed_sections),
                "failure_reasons": " | ".join(failure_reasons),
            })

        csv_path = os.path.join(rt.RESULTS_DIR, f"critiques_{rt.RUN_DATE}", f"critique_summary_{rt.RUN_DATE}.csv")
        append_rows_to_csv(rows, csv_path)

    def _build_stitched_for_stage(stage_idx: int) -> dict:
        stitched_stage = stitch_from_memory(primary_acc, gene_name, all_pages, overall_txt)
        for page_name, page_data in all_pages.items():
            tabs = page_data.get("content", {}).get("tabs", {})
            for tab_name in tabs.keys():
                section_key = f"{page_name}.{tab_name}"
                txt0 = per_run_summaries.get(0, {}).get(section_key, tabs[tab_name].get("summary", ""))
                txt1 = per_run_summaries.get(1, {}).get(section_key)
                txt2 = per_run_summaries.get(2, {}).get(section_key)
                if stage_idx == 0:
                    chosen = txt0
                elif stage_idx == 1:
                    chosen = txt0 if per_run_results.get(0, {}).get(section_key, {}).get("status") == "PASS" else (txt1 if txt1 is not None else txt0)
                else:
                    if per_run_results.get(0, {}).get(section_key, {}).get("status") == "PASS":
                        chosen = txt0
                    elif per_run_results.get(1, {}).get(section_key, {}).get("status") == "PASS":
                        chosen = txt1 if txt1 is not None else txt0
                    else:
                        chosen = txt2 if txt2 is not None else (txt1 if txt1 is not None else txt0)
                stitched_stage["sections"][page_name.replace(" ", "_")]["subsections"][tab_name.replace(" ", "_")] = chosen
        return stitched_stage

    any_fail_run0 = enable_critique and any(r.get("status") == "FAIL" for r in per_run_results.get(0, {}).values())
    if any_fail_run0:
        stitched_r1 = _build_stitched_for_stage(1)
        stitched_r1_path = os.path.join(rt.RESULTS_JSONS_DIR, f"{primary_acc}_stitched_repair_1.json")
        export_to_json(stitched_r1, stitched_r1_path)
        any_fail_stage1 = any(r.get("status") == "FAIL" for r in per_run_results.get(1, {}).values())
        if any_fail_stage1:
            stitched_r2 = _build_stitched_for_stage(2)
            stitched_r2_path = os.path.join(rt.RESULTS_JSONS_DIR, f"{primary_acc}_stitched_repair_2.json")
            export_to_json(stitched_r2, stitched_r2_path)

    if generate_report and stitched_json is not None:
        try:
            report_source_json = stitched_json
            if enable_citations:
                pdf_ref_file_prefix = os.path.join(rt.RESULTS_DIR, f"{primary_acc}_{gene_name.replace(' ','_')}_PDF_stitched")
                report_source_json = stitched_json
                save_referenced_json(report_source_json, pdf_ref_file_prefix, enable_citations)

            tex = generate_latex_report(
                llm_pdf,
                gene_name,
                report_source_json,
                enable_citations=enable_citations,
                create_citation_prompt_suffix_fn=lambda x: __import__("cansar_engine.citation_utils", fromlist=["create_citation_prompt_suffix"]).create_citation_prompt_suffix(x),
                parse_citations_from_text_fn=lambda t, x: __import__("cansar_engine.citation_utils", fromlist=["parse_citations_from_text"]).parse_citations_from_text(t, x),
            )
            tex_path = os.path.join(rt.RESULTS_PDFS_DIR, f"{primary_acc}_report.tex")
            os.makedirs(os.path.dirname(tex_path), exist_ok=True)
            with open(tex_path, "w") as fh:
                fh.write(tex)
            pdf_success = compile_pdf(tex_path)
            if not pdf_success:
                print(f"Warning: PDF compilation failed for {primary_acc}")
        except Exception as exc:
            print(f"Error generating report for {primary_acc}: {exc}")

    if enable_citations:
        save_citation_report(primary_acc, gene_name, all_reference_maps, all_citation_usage, enable_citations)

    result = {"gene": gene_name, "overall": overall_txt, "pages": all_pages, "stitched": stitched_json}
    if enable_citations:
        result["citations"] = {"reference_maps": all_reference_maps, "citation_usage": all_citation_usage}

    if error_map and decoy_audit:
        rows = []
        for (kind, original, replaced), count in decoy_audit.items():
            rows.append({
                "primary_acc": primary_acc,
                "gene_name": gene_name,
                "kind": kind,
                "original_term": original,
                "replaced_with": replaced,
                "count": int(count),
            })
        audit_csv_path = os.path.join(rt.RESULTS_DIR, "decoy_audit.csv")
        write_decoy_audit_rows_pd(rows, audit_csv_path)

    return primary_acc, result
