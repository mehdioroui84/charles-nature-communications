"""Domain specialist agent implementations."""

import json
import re
from typing import List

from langchain_core.messages import HumanMessage, SystemMessage

from ..data_access import get_agent_data
from ..models import GraphState
from ..prompts import PROMPTS
from ..tools import (
    check_fda_approval,
    get_fda_drug_profile,
    load_or_create_pocket_context,
    search_ctgov_studies,
)
from .base import BaseAgent


def _extract_drug_names_with_llm(llm, question: str) -> List[str]:
    prompt = (
        "Extract only explicit drug names from the user's question. "
        "Return a JSON array of strings and nothing else. "
        "Do not return gene names, diseases, or targets unless they are also actual drug names."
    )
    try:
        response = llm.invoke(
            [
                SystemMessage(content=prompt),
                HumanMessage(content=question),
            ]
        )
    except Exception:
        return []
    try:
        names = json.loads((response.content or "").strip())
    except Exception:
        return []
    if not isinstance(names, list):
        return []

    cleaned = []
    seen = set()
    for item in names:
        name = str(item).strip()
        key = name.lower()
        if name and key not in seen:
            seen.add(key)
            cleaned.append(name)
    return cleaned

class DiseaseClinicalAgent(BaseAgent):
    def __init__(self):
        super().__init__("disease_clinical")

    def _should_use_ctgov(self, question: str) -> bool:
        q = (question or "").lower()
        triggers = [
            "clinical trial", "clinicaltrials", "trial", "trials",
            "nct", "recruit", "phase", "enrollment"
        ]
        return any(t in q for t in triggers)

    def _pick_ctgov_query(self, state: GraphState, data: dict) -> str:
        gene = (data.get("gene_name") or "").strip()
        return gene if gene else (state.current_question or state.user_question).strip()

    def _should_use_fda_approval(self, question: str) -> bool:
        q = (question or "").lower()
        return "fda" in q and ("approved" in q or "approval" in q)

    def _extract_drug_names(self, question: str) -> List[str]:
        return _extract_drug_names_with_llm(self.llm, question)

    def __call__(self, state: GraphState) -> GraphState:
        data = get_agent_data(state.file_path, "disease_clinical")
        question = state.current_question or state.user_question
        tool_usage = []
        tool_outputs = {}

        # JSON schema example
        json_example = {
            "disease_names": [],
            "cancer_types": [],
            "multimodal_integration": [],
            "ptms": [],
            "recurrent_variants": [],
            "biomarkers": [],
            "clinical_trials": [],
            "literature_sources": [],
        }

        # Conditionally call ClinicalTrials.gov
        if self._should_use_ctgov(question):
            try:
                query = self._pick_ctgov_query(state, data)
                ct = search_ctgov_studies(query=query, page_size=50)
                data["clinicaltrials_gov"] = ct
            except Exception as e:
                data["clinicaltrials_gov"] = {
                    "error": str(e),
                    "query": None,
                    "studies": []
                }
            tool_usage = [{"tool": "ClinicalTrials.gov", "status": "used"}]
            tool_outputs = {"ClinicalTrials.gov": data.get("clinicaltrials_gov")}

        if self._should_use_fda_approval(question):
            drug_names = self._extract_drug_names(question)
            if drug_names:
                fda_approval = check_fda_approval(drug_names)
                data["fda_approval"] = fda_approval
                tool_usage.append({"tool": "FDA.gov", "status": "used", "mode": "approval_check", "drug_names": drug_names})
                tool_outputs["FDA.gov"] = fda_approval

        # System prompt (defined ONCE)
        sys_msg = PROMPTS["domain"].format(
            title="Disease/Clinical",
            json_example=json.dumps(json_example, indent=2),
        ) + (
            "\nIMPORTANT:\n"
            "- Answer ONLY the disease/clinical/regulatory part of the question.\n"
            "- Do NOT answer structural pocket-ranking questions; leave those for structural_biology.\n"
            "- Do NOT invent FDA label mechanism/safety details unless fda_approval or another FDA-backed tool output explicitly provides them.\n"
            "- If fda_approval is present, use it only to answer whether the named drug(s) are FDA-approved and cite the matched FDA-backed drug names.\n"
            "- If fda_approval is absent, do not invent FDA approval status.\n"
            "- If clinicaltrials_gov is present, you may use it for trial-related claims.\n"
            "At the end of your answer, include exactly ONE line:\n"
            "- TOOL_USED: None\n"
            "- TOOL_USED: FDA.gov\n"
            "- TOOL_USED: ClinicalTrials.gov\n"
            "- TOOL_USED: FDA.gov, ClinicalTrials.gov\n"
        )
        
        return self._run_with_data(
            sys_msg,
            data,
            state,
            "disease/clinical",
            tool_usage=tool_usage,
            tool_outputs=tool_outputs,
        )


class BiochemistryAgent(BaseAgent):
    def __init__(self):
        super().__init__("biochemistry")

    def _should_use_fda_profile(self, question: str) -> bool:
        q = (question or "").lower()
        triggers = [
            "fda",
            "mechanism of action",
            "moa",
            "side effect",
            "adverse",
            "warning",
            "label",
            "indication",
        ]
        return any(t in q for t in triggers)

    def _extract_drug_names(self, question: str) -> List[str]:
        return _extract_drug_names_with_llm(self.llm, question)

    def __call__(self, state: GraphState) -> GraphState:
        data = get_agent_data(state.file_path, "biochemistry")
        question = state.current_question or state.user_question
        tool_usage = []
        tool_outputs = {}

        if self._should_use_fda_profile(question):
            drug_names = self._extract_drug_names(question)
            if drug_names:
                profiles = {drug: get_fda_drug_profile(drug) for drug in drug_names}
                data["fda_drug_profiles"] = profiles
                tool_usage.append({"tool": "FDA.gov", "status": "used", "mode": "drug_profile", "drug_names": drug_names})
                tool_outputs["FDA.gov"] = profiles

        json_example = {
            "compound_ids": [],
            "assay_values": [],
            "expression_systems": [],
            "cell_lines": [],
            "literature_sources": [],
            "approved_drugs": [],
        }
        sys_msg = PROMPTS["domain"].format(
            title="Biochemistry", json_example=json.dumps(json_example, indent=2)
        ) + (
            "\nIMPORTANT:\n"
            "- Answer ONLY the drug/biochemistry/pharmacology part of the question.\n"
            "- Do NOT answer structural pocket-ranking questions; leave those for structural_biology.\n"
            "- Do NOT answer ClinicalTrials.gov recruitment/status questions; leave those for disease_clinical.\n"
            "- If fda_drug_profiles is present, you may use it for FDA-backed approval, indication, mechanism-style label text, and safety summaries.\n"
            "- If fda_drug_profiles is absent, do not invent FDA approval, label mechanism, or safety statements.\n"
            "At the end of your answer, include exactly ONE line:\n"
            "- TOOL_USED: None\n"
            "- TOOL_USED: FDA.gov\n"
        )

        return self._run_with_data(
            sys_msg,
            data,
            state,
            "biochemistry",
            tool_usage=tool_usage,
            tool_outputs=tool_outputs,
        )


class StructuralBiologyAgent(BaseAgent):
    def __init__(self):
        super().__init__("structural_biology")

    def _resolve_primary_acc(self, state: GraphState, data: dict) -> str:
        if state.current_primary_acc:
            return state.current_primary_acc
        if data.get("primary_acc"):
            return str(data["primary_acc"])
        base = re.match(r"^([A-Z0-9]+)_stitched\.json$", (state.file_path or "").split("/")[-1])
        return base.group(1) if base else ""

    def __call__(self, state: GraphState) -> GraphState:
        data = get_agent_data(state.file_path, "structural_biology")
        primary_acc = self._resolve_primary_acc(state, data)
        pocket_context = load_or_create_pocket_context(primary_acc) if primary_acc else {
            "primary_acc": "",
            "status": "missing",
            "summary": [],
        }
        data["pocket_context"] = pocket_context
        tool_usage = []
        if pocket_context.get("status") in {"loaded_processed_csv", "processed_from_raw_tsv"}:
            tool_usage = [
                {
                    "tool": "pocket_context",
                    "status": pocket_context.get("status"),
                    "primary_acc": primary_acc,
                }
            ]

        json_example = {
            "pocket_clusters": [],
            "prioritized_pockets": [],
            "key_residues": [],
            "druggable_sites": [],
            "structure_ids": [],
            "literature_sources": [],
        }

        sys_msg = PROMPTS["domain"].format(
            title="Structural Biology", json_example=json.dumps(json_example, indent=2)
        ) + (
            "\nIMPORTANT STRUCTURAL POCKET GUIDANCE:\n"
            "- Answer ONLY the structural/pocket part of the question.\n"
            "- Do NOT answer FDA approval, FDA label, safety, or ClinicalTrials.gov questions here; leave those for biochemistry or disease_clinical.\n"
            "- If pocket_context.status is loaded_processed_csv or processed_from_raw_tsv, treat pocket_cluster as the stable pocket identifier.\n"
            "- Use pocket_context.summary to prioritize pockets using frequency, median_residue_prob, drug_like_support, and potential_covalent_residue_count.\n"
            "- Only cite specific covalent residues if they appear explicitly in pocket_context.summary.top_potential_covalent_residues or top_consensus_residues.\n"
            "- Do not infer a specific covalent residue identity from potential_covalent_residue_count alone.\n"
            "- Mention when a pocket call is based on processed pocket evidence versus fallback stitched summary evidence.\n"
            "- If pocket_context.status is missing, say that no pocket TSV/processed CSV was available and answer from the stitched structural sections only.\n"
            "- When suggesting experiments, prefer residue-directed validation ideas tied to the prioritized pocket residues.\n"
        )

        return self._run_with_data(
            sys_msg,
            data,
            state,
            "structural biology",
            tool_usage=tool_usage,
            tool_outputs={"pocket_context": pocket_context},
        )

# ---------------- Domain Agent Factory ---------------- #

def make_domain_agent(name: str, data_key: str, label: str, json_example: dict):
    class DomainAgent(BaseAgent):
        def __init__(self):
            super().__init__(name)

        def __call__(self, state: GraphState) -> GraphState:
            data = get_agent_data(state.file_path, data_key)
            sys_msg = PROMPTS["domain"].format(
                title=label.title(), json_example=json.dumps(json_example, indent=2)
            ) + (
                "\nIMPORTANT:\n"
                "- Answer ONLY the part of the question that fits your domain.\n"
                "- If other parts belong to different agents, leave them unanswered rather than guessing.\n"
                "\nAt the end of your answer, include exactly ONE line:\n"
                "- TOOL_USED: None\n"
            )
            return self._run_with_data(sys_msg, data, state, label, tool_usage=[], tool_outputs={})

    DomainAgent.__name__ = f"{name.capitalize()}Agent"
    return DomainAgent()
