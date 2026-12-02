"""Compatibility facade for legacy imports.

New code should import from specialized modules:
- settings.py
- helpers.py
- logging_utils.py
- llm.py
- data_access.py
- tools/
"""

from .data_access import get_agent_data, load_primer
from .helpers import (
    _norm_section_key,
    _summarize_pubmed_result_text,
    first_line,
    parse_set_gene,
    sanitize_input,
    stitched_path_for_acc,
)
from .llm import ACTIVE_LLM, get_active_llm, openai_llm_4o, openai_llm_41, openai_llm_41_mini
from .logging_utils import SimpleLogger, logger
from .settings import CTGOV_BASE_URL, PRIMER_PATH, STITCHED_DIR
from .tools.ctgov import search_ctgov_studies
from .tools.pubmed import parse_pubmed_article, search_pubmed

__all__ = [
    "first_line",
    "_summarize_pubmed_result_text",
    "stitched_path_for_acc",
    "parse_set_gene",
    "sanitize_input",
    "_norm_section_key",
    "PRIMER_PATH",
    "STITCHED_DIR",
    "CTGOV_BASE_URL",
    "load_primer",
    "SimpleLogger",
    "logger",
    "openai_llm_4o",
    "openai_llm_41",
    "openai_llm_41_mini",
    "ACTIVE_LLM",
    "get_active_llm",
    "get_agent_data",
    "search_pubmed",
    "parse_pubmed_article",
    "search_ctgov_studies",
]
