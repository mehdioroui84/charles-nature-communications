from __future__ import annotations

from tab_summarization_core import data_fetch as core_data_fetch
from tab_summarization_core import reporting as core_reporting
from tab_summarization_core.critique import CritiqueResult, critique_agent as core_critique_agent, repair_summary as core_repair_summary, critique_then_repair_tab as core_critique_then_repair_tab
from tab_summarization_core.llm_clients import llama_llm, openai_llm_4o, openai_llm_4omini, openai_llm_o3mini, openai_llm_41, openai_llm_41_mini
from tab_summarization_core.retry_utils import call_with_retry

from . import runtime as rt


def critique_agent(summary_text: str, source_json: dict, llm=None) -> CritiqueResult:
    return core_critique_agent(summary_text, source_json, llm=llm)


def repair_summary(summary_text: str, source_json: dict, failure_reason: str = "", llm=None) -> str:
    return core_repair_summary(summary_text, source_json, style_rule=rt.STYLE_RULE, summary_rule=rt.SUMMARY_RULE, failure_reason=failure_reason, llm=llm)


def critique_then_repair_tab(summary_text: str, source_json: dict, critique_llm=None, repair_llm=None, max_repairs: int = 2):
    return core_critique_then_repair_tab(summary_text, source_json, style_rule=rt.STYLE_RULE, summary_rule=rt.SUMMARY_RULE, critique_llm=critique_llm, repair_llm=repair_llm, max_repairs=max_repairs)


def get_llm(model_name="GPT-4o"):
    if model_name == "llama":
        return llama_llm(rt.MDA_API_KEY)
    if model_name == "GPT-4o":
        return openai_llm_4o()
    if model_name == "GPT-4o-mini":
        return openai_llm_4omini()
    if model_name == "o3-mini":
        return openai_llm_o3mini()
    if model_name == "GPT-41":
        return openai_llm_41()
    if model_name == "GPT_41_mini":
        return openai_llm_41_mini()


def read_json(url: str):
    return core_data_fetch.read_json(url)


def extract_data_from_path(data, path):
    return core_data_fetch.extract_data_from_path(data, path)


def find_latest_cansar_tsv():
    return core_data_fetch.find_latest_cansar_tsv(rt.root_dir)


def get_csv_path_for_tsv(tsv_path):
    return core_data_fetch.get_csv_path_for_tsv(tsv_path, rt.ROOT_DATA_DIR)


def ensure_structured_csv():
    return core_data_fetch.ensure_structured_csv(rt.root_dir, rt.ROOT_DATA_DIR)


def normalize_disease_scores(disease_scores: dict) -> dict:
    return core_data_fetch.normalize_disease_scores(disease_scores)


def extract_disease_type_info(cansar_data: dict) -> dict:
    return core_data_fetch.extract_disease_type_info(cansar_data)


def get_structural_ligandability_data(primary_acc: str) -> dict:
    return core_data_fetch.get_structural_ligandability_data(primary_acc)


def get_pharmacological_agents_data(primary_acc: str) -> dict:
    return core_data_fetch.get_pharmacological_agents_data(primary_acc)


def get_mutation_data(primary_acc: str) -> dict:
    return core_data_fetch.get_mutation_data(primary_acc)


def get_interactome_data(primary_acc: str, gene_name: str = None, confidence_threshold: float = 0.2, tab_info: dict = None, verbose=False, get_gene_name_fn=None) -> dict:
    return core_data_fetch.get_interactome_data(
        primary_acc,
        gene_name=gene_name,
        confidence_threshold=confidence_threshold,
        tab_info=tab_info,
        verbose=verbose,
        ensure_structured_csv_fn=ensure_structured_csv,
        get_gene_name_fn=get_gene_name_fn,
        uniprot_df=rt.uniprot_df,
    )


def fix_latex_formatting(text: str) -> str:
    return core_reporting.fix_latex_formatting(text)


def generate_latex_report(llm, gene_name, stitched_json: dict, target_words_per_section: int = 120, enable_citations: bool = False, create_citation_prompt_suffix_fn=None, parse_citations_from_text_fn=None):
    return core_reporting.generate_latex_report(
        llm=llm,
        gene_name=gene_name,
        stitched_json=stitched_json,
        target_words_per_section=target_words_per_section,
        enable_citations=enable_citations,
        style_rule=rt.STYLE_RULE,
        conciseness_rule=rt.CONCISENESS_RULE,
        summary_rule=rt.SUMMARY_RULE,
        summary_templates=rt.summary_templates,
        create_citation_prompt_suffix_fn=create_citation_prompt_suffix_fn,
        parse_citations_from_text_fn=parse_citations_from_text_fn,
    )


def compile_pdf(tex_path: str) -> bool:
    return core_reporting.compile_pdf(tex_path, rt.RESULTS_PDFS_DIR)
