"""Data access helpers for stitched target JSONs and primer text."""

import json
from typing import Optional

from .helpers import _norm_section_key
from .settings import PRIMER_PATH


def load_primer(path: str = PRIMER_PATH) -> str:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read().strip()
    except Exception:
        return ""


def get_agent_data(file_path, agent_type):
    with open(file_path, "r") as f:
        data = json.load(f)

    if agent_type == "full":
        return data

    agent_sections = {
        "biochemistry": ["Chemistry", "Experimental Tools"],
        "structural_biology": ["Ligandability", "Features", "Multimodal_Integration"],
        "disease_clinical": ["Disease Types", "Multimodal_Integration"],
        "systems_biology": ["Signalling", "Multimodal_Integration", "Features", "Disease Types"],
    }

    if agent_type not in agent_sections:
        raise ValueError(f"Invalid agent_type. Must be one of: {list(agent_sections.keys()) + ['full']}")

    sections_in_file = data.get("sections", {}) or {}
    norm_to_actual = {_norm_section_key(k): k for k in sections_in_file.keys()}

    CANONICAL_TOPLEVEL = {
        "Disease Types": ["Disease_Types", "DiseaseTypes"],
        "Experimental Tools": ["Experimental_Tools"],
        "Multimodal_Integration": ["Multimodal_Integration", "Mutations"],
        "Ligandability": ["Ligandability"],
        "Signalling": ["Signalling"],
        "Chemistry": ["Chemistry"],
        "Features": ["Features"],
        "Mutations": ["Mutations"],
    }

    def _get_toplevel_section(actual_candidates: list):
        for cand in actual_candidates:
            actual_key = norm_to_actual.get(_norm_section_key(cand))
            if actual_key and actual_key in sections_in_file:
                return sections_in_file[actual_key]
        return None

    relevant_sections = {}
    for canonical_name in agent_sections[agent_type]:
        if _norm_section_key(canonical_name) == _norm_section_key("Multimodal_Integration"):
            mut = _get_toplevel_section(CANONICAL_TOPLEVEL["Mutations"])
            if mut is not None:
                relevant_sections["Multimodal_Integration"] = mut
            continue
        candidates = CANONICAL_TOPLEVEL.get(canonical_name, [canonical_name])
        obj = _get_toplevel_section(candidates)
        if obj is not None:
            relevant_sections[canonical_name] = obj

    return {
        "primary_acc": data.get("primary_acc"),
        "gene_name": data.get("gene_name"),
        "sections": relevant_sections,
    }
