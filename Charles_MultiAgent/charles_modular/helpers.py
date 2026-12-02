"""General helper utilities shared across modules."""

import re
from typing import Optional, Tuple

from .stitched_locator import stitched_path_for_acc as _resolve_stitched_path_for_acc


def first_line(s: str) -> str:
    """Return the first line of a string (used for query extraction)."""
    return (s or "").strip().split("\n", 1)[0]


def _summarize_pubmed_result_text(result: str, query: str) -> str:
    """Produce a compact 'Retrieved X articles' summary line when available."""
    for line in result.splitlines():
        low = line.lower()
        if "retrieved:" in low:
            idx = low.find("retrieved:")
            return f"Retrieved {line[idx + len('retrieved:'):].strip()} articles for query: {query}"
    return f"Search successful for query: {query}"


def stitched_path_for_acc(primary_acc: str) -> Optional[str]:
    """Resolve stitched file path for accession from chunk_*/run_1 sources."""
    return _resolve_stitched_path_for_acc(primary_acc)


def parse_set_gene(text: str) -> Tuple[Optional[str], Optional[str]]:
    """Return (gene_symbol_or_name, primary_acc) from planner output if present."""
    gene = None
    acc = None
    for line in (text or "").splitlines():
        u = line.strip()
        if u.upper().startswith("SET_GENE:"):
            gene = u.split(":", 1)[1].strip()
        if u.upper().startswith("SET_PRIMARY_ACC:"):
            acc = u.split(":", 1)[1].strip()
    return gene, acc


def sanitize_input(s: str) -> str:
    """Minimal sanitation for gene/user text used in UniProt string matching."""
    if s is None:
        return ""
    s = str(s)
    s = re.sub(r"[^A-Za-z0-9 _\-]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _norm_section_key(s: str) -> str:
    return re.sub(r"[\s_\-]+", "", (s or "").strip().lower())
