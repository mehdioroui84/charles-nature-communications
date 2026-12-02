from __future__ import annotations

import os
from copy import deepcopy

from tab_summarization_core.llm_clients import openai_llm_41_mini

from . import runtime as rt
from .adapters import (
    extract_disease_type_info,
    extract_data_from_path,
    get_interactome_data,
    get_mutation_data,
    get_pharmacological_agents_data,
    get_structural_ligandability_data,
    read_json,
)
from .chunking import summarize_data, summarize_in_chunks
from .citation_utils import (
    add_reference_citations,
    create_citation_prompt_suffix,
    parse_citations_from_text,
    save_referenced_json,
)
from .common_utils import export_to_json, extract_content, timed_execution
from .decoy_utils import inject_adversarial_errors


def generate_conclusion(llm, combined_text: str):
    final_prompt = (
        rt.STYLE_RULE + "\n"
        "Act as a domain-expert summariser BUT ONLY include information that are provided in the source data.\n"
        "Write a concise, integrated conclusion using only the information in the summaries below."
        + rt.SUMMARY_RULE
        + "\n"
        + f"{combined_text}"
    )
    from tab_summarization_core.retry_utils import call_with_retry

    return call_with_retry(llm.invoke, final_prompt)


def get_gene_name(primary_acc, uniprot_df):
    acc_cleaned = str(primary_acc).strip().upper()
    match_row = uniprot_df[uniprot_df["primaryAccession"].str.upper() == acc_cleaned]
    if not match_row.empty:
        gene_name = match_row.iloc[0].get("primaryGeneName")
        return gene_name if isinstance(gene_name, str) and gene_name.strip() else "Unknown"
    return "Unknown"


def summarize_page(page_name, primary_acc, gene_name, llm, llm_insight, save_to_json=False, error_map=None, enable_citations=False, decoy_audit=None, results_dir=None):
    page_content = rt.summary_templates["Page Name"][page_name]
    out_dir = results_dir or rt.RESULTS_DIR
    os.makedirs(out_dir, exist_ok=True)

    def safe_name(s: str) -> str:
        return str(s).replace(" ", "_").replace("/", "_")

    page_result = {
        "primary_acc": primary_acc,
        "gene_name": gene_name,
        "page_name": page_name,
        "content": {"tabs": {}, "final_conclusion": ""},
    }

    page_reference_maps = {}
    page_citation_usage = {}

    for tab_name, tab_info in page_content["tabs"].items():
        if tab_info.get("data_source") == "tsv_file":
            tab_data = get_interactome_data(primary_acc, gene_name, tab_info=tab_info, get_gene_name_fn=get_gene_name)
        elif page_name == "Mutations":
            tab_data = get_mutation_data(primary_acc)
        elif page_name == "Ligandability" and tab_name == "STRUCTURAL LIGANDABILITY":
            tab_data = get_structural_ligandability_data(primary_acc)
        elif page_name == "Ligandability" and tab_name == "PHARMACOLOGICAL AGENTS":
            tab_data = get_pharmacological_agents_data(primary_acc)
        elif page_name == "Disease Types":
            api_url = tab_info["api"].format(primary_acc=primary_acc)
            api_resp = read_json(api_url)
            if api_resp:
                cansar_block = api_resp.get("data", {}).get("cansar_db", {})
                tab_data = extract_disease_type_info(cansar_block)
            else:
                tab_data = {"error": "API request failed", "disease_scores": {}, "per_disease": {}}
        else:
            api_url = tab_info["api"].format(primary_acc=primary_acc)
            api_resp = read_json(api_url)
            if api_resp:
                property_paths = tab_info.get("property_path", [])
                if property_paths and isinstance(property_paths[0], list):
                    tab_data = {}
                    used_keys = set()
                    for i, path in enumerate(property_paths):
                        path_data = extract_data_from_path(api_resp, path)
                        if path:
                            key = path[-1]
                            if key in used_keys:
                                key = f"{path[-2]}_{path[-1]}" if len(path) > 1 else f"path_{i+1}_{key}"
                            if key in used_keys:
                                key = f"path_{i+1}_{key}"
                        else:
                            key = f"path_{i+1}"
                        used_keys.add(key)
                        tab_data[key] = path_data
                else:
                    tab_data = extract_data_from_path(api_resp, property_paths)
            else:
                tab_data = {"error": f"No data available due to API error for {api_url}"}

        if error_map:
            if tab_data is None:
                tab_data = {}
            elif not isinstance(tab_data, (dict, list)):
                tab_data = {"data": str(tab_data)}
            tab_data = inject_adversarial_errors(tab_data, error_map, audit_counter=decoy_audit)

        ref_prefix = f"{page_name[:3].lower()}.{tab_name[:3].lower()}"
        tab_data, reference_map = add_reference_citations(tab_data, enable_citations=enable_citations, ref_prefix=ref_prefix)
        tab_source_for_llm = deepcopy(tab_data)

        if enable_citations:
            page_reference_maps[tab_name] = reference_map
            safe_tab = safe_name(tab_name)
            safe_page = safe_name(page_name)
            ref_file_prefix = os.path.join(out_dir, f"{primary_acc}_{safe_page}_{safe_tab}")
            save_referenced_json(tab_data, ref_file_prefix, enable_citations)

        citation_suffix = create_citation_prompt_suffix(enable_citations)
        template_text = tab_info.get("summary", "")
        prompt = (
            rt.STYLE_RULE
            + "\n"
            + f"You are a helpful pharmacologist AI assistant. The primary gene of interest is '{gene_name}' (accession ID: {primary_acc}).\n"
            + f"Here is example guidance: {template_text}\n"
            + "Analyze the actual data below and summarize precisely.\n"
            + "Makes it very very strict to summarize data only from the source data. "
            + rt.SUMMARY_RULE
            + "\n"
            + f"Actual Data: {tab_data}\n"
            + citation_suffix
        )

        summary_text, t_taken = timed_execution(
            summarize_in_chunks,
            prompt,
            max_input_tokens=rt.chunk_size,
            model_name="gpt-4o-preview",
            llm=llm,
            conclusion_fn=generate_conclusion,
        )

        if enable_citations:
            summary_text, citations_used = parse_citations_from_text(summary_text, enable_citations)
            page_citation_usage[tab_name] = citations_used

        page_result["content"]["tabs"][tab_name] = {"summary": summary_text, "source_data": tab_source_for_llm}
        print(f"=== {tab_name} Summary ===\\n{summary_text}\\nTime taken: {round(t_taken,2)}s\\n")

    combined = "\n".join(f"{k}: {v['summary']}" for k, v in page_result["content"]["tabs"].items())
    overall_template = page_content["overall"]
    citation_suffix = create_citation_prompt_suffix(enable_citations)

    combined_input = (
        rt.STYLE_RULE
        + "\n"
        + rt.SUMMARY_RULE
        + "\n"
        + f"The gene of interest is '{gene_name}' (accession ID: {primary_acc}).\\n"
        + f"{overall_template}\\n"
        + "Using only the tab summaries below, write an integrated conclusion.\\n"
        + "All facts (names, numbers, etc) must be ONLY from the source data. Do not invent or report facts that are not in the source data.\\n"
        + f"{combined}\\n"
        + citation_suffix
    )

    intermediate_text = summarize_in_chunks(combined_input, max_input_tokens=rt.chunk_size, model_name="gpt-4o-preview", llm=llm_insight, conclusion_fn=generate_conclusion)

    final_prompt = (
        rt.STYLE_RULE
        + "\n"
        + rt.SUMMARY_RULE
        + "\n"
        + "Refine the paragraph below; keep it factual and impersonal. ONLY include information that are provided in the source data.\\n\\n"
        + f"{intermediate_text}\\n"
        + citation_suffix
    )

    final_resp, t_final = timed_execution(summarize_data, llm_insight, final_prompt)
    final_text = extract_content(final_resp)

    if enable_citations:
        final_text, final_citations = parse_citations_from_text(final_text, enable_citations)
        page_citation_usage["final_conclusion"] = final_citations

    page_result["content"]["final_conclusion"] = final_text
    print(f"=== Final Conclusion ===\\n{final_text}\\nTime taken: {round(t_final,2)}s\\n")

    if enable_citations:
        page_result["citations"] = {"reference_maps": page_reference_maps, "citation_usage": page_citation_usage}

    if rt.SAVE_INDIVIDUAL_SUMMARIES and save_to_json:
        safe_page = safe_name(page_name)
        fname = os.path.join(out_dir, f"{primary_acc}_{safe_page}_summary.json")
        export_to_json(page_result, fname)

    return page_result
