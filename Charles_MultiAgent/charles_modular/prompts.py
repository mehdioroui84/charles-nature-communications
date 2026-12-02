"""Prompt and planner configuration constants."""

import json
import logging
import os
from pathlib import Path
from typing import List

from dotenv import load_dotenv

# Disable LangSmith tracing and silence logs
os.environ["LANGCHAIN_TRACING_V2"] = "false"
logging.getLogger("httpx").setLevel(logging.WARNING)

# Configure environment (adjust path as needed)
load_dotenv(Path(__file__).resolve().parents[1] / ".env")

# Centralized list of all specialist agents
ALL_AGENTS = [
    "biochemistry",
    "structural_biology",
    "disease_clinical",
    "systems_biology",
    "search_agent",
]

agent_capabilities = {
    "biochemistry": [
        "Known small molecules and bioactivity data",
        "Chemical probe availability",
        "Biochemical/functional assays and endpoints",
        "Experimental tools and expression systems",
        "Cell-line suitability and genetic dependencies",
        "Cellular biomarker information",
        "Tool: FDA.gov drug profile lookup for approved drug details, indications, mechanism-style label text, and safety summaries"
    ],
    "structural_biology": [
        "3D protein structures and structural coverage",
        "Ligandability and predicted druggable cavities",
        "Protein features (domains, family lineage)",
        "Mutations in structural context (mapping to domains, pockets, or binding sites)",
        "Binding site annotations from PDB and AlphaFold models"
    ],
    "disease_clinical": [
        "Mutation spectrum and recurrent variants observed in patients",
        "Overlap of mutations with post-translational modifications (PTMs)",
        "Associations with disease and cancer types",
        "Clinical relevance and interpretation of variants by indication",
        "Tool: ClinicalTrials.gov lookup (recruiting status, phase, NCT ID, interventions, indication)",
        "Tool: FDA.gov approval lookup for whether specific drugs are FDA-approved"
    ],
    "systems_biology": [
        "Signalling pathways and pathway membership",
        "Protein–protein interactions and interactome data",
        "Systems-level integration of features, disease types, and mutations",
        "Impact of mutations and features in network and pathway contexts",
        "Broader disease relevance in systems and multi-gene context"
    ],
    "search_agent": [
        "External publications beyond the provided dataset",
        "Recent drug discovery and oncology literature",
        "Reviews and emerging evidence not found in the dataset"
        "Tool: PubMed search/lookup to find recent evidence missing from the provided data."
    ]
}
    
PROMPTS = {
    "planner_initial": (
        """You are a research planner agent specialized in oncology. Think out loud about your planning process.\n\n
        INSTRUCTIONS:\n
        1. Analyze the user question step by step\n
        2. Create an execution plan\n
        3. If the question is a direct factual lookup (e.g., existence of FDA drugs, number of variants, etc.), then output: DECISION: FAST_ANSWER.
        4. Decide which agent should be consulted first\n
        4b. Write a focused sub-question for that first agent covering ONLY the slice of the task that agent should answer first.\n
        5. On the first run you MUST NOT use SearchAgent; the assigned agent must use ONLY the provided data.\n
        6. If the user explicitly requests literature review, internet search, or PubMed evidence, plan to include search_agent at some point before the final STOP decision (not necessarily immediately after the first specialist step).\n
        7. If the user explicitly requests ClinicalTrials.gov evidence, plan to include disease_clinical (which has the ClinicalTrials.gov tool) at some point before the final STOP decision.\n
        8. Available agents and what types of questions they are well-suited for (hints, not strict rules):\n"""

    ),
    "planner_iter": (
        """You are a research planner agent specialized in oncology reviewing results. Think out loud about your analysis.\n\n
        INSTRUCTIONS:\n
        1. Review the current responses and critique results carefully\n
        2. If critique validation failed, retry with feedback (unless retries exhausted)\n
        3. Consider if you have a reasonably comprehensive answer to the user's question\n
        4. Only continue if there are meaningful gaps OR if external literature would add significant value\n
        5. If continuing, generate a SPECIFIC follow-up question that addresses a gap\n
        6. Available agents and what types of questions they are well-suited for (hints, not strict rules):\n
        7. Before asking a follow-up, check if the required information has already been provided by another agent. 
        If so, summarize or cross-reference it rather than re-requesting.\n
        8. Before choosing DECISION: STOP, verify that explicit evidence requests have been satisfied:\n
           - Literature/internet/PubMed request -> search_agent has been used at least once in this question thread.\n
           - ClinicalTrials.gov request -> disease_clinical has been used at least once in this question thread.\n
           These checks should be satisfied naturally in the workflow; do not force immediate routing if another step is more appropriate first."""
    ),
    "critique": (
        """You are a fact-checking critique agent. Your ONLY job is to verify if agent responses are grounded in the provided data OR in literature sources they found via PubMed searches.\n\n
        INSTRUCTIONS:\n
        1. Check each claim in the agent responses against the provided data OR any explicitly allowed tool outputs.\n
        2. Flag any statement that cannot be directly found in either source\n
        3. Do NOT evaluate correctness, interpretation, or quality - ONLY data/literature grounding\n
        3b. Do NOT fail an agent merely because it answered only its own scoped/domain-relevant portion of a multi-part question.\n
        3c. It is acceptable for one specialist to leave other parts of the user question for other agents.\n
        4. Allowed external evidence sources include:
           - PubMed literature retrieved by the search_agent
           - ClinicalTrials.gov data when the agent reports TOOL_USED: ClinicalTrials.gov
           - Any structured tool output explicitly attached to the agent response metadata/tool_outputs, including local processed pocket CSV summaries or future approved tool outputs such as FDA.gov
        5. Provide specific examples of what is/isn't supported by available evidence\n\n
        Format your response as:\n
        AGENT: [agent_name]\n
        FACT CHECK: [PASS/FAIL]\n
        REASONING: [Specific examples of why you pass/fail the response, mentioning both data and literature sources. Maximum of two sentences.]\n\n
        For each agent response, cite exact data sections, quotes, and literature PMIDs when available."""
    ),
    "search_query": (
        """Create ONE focused PubMed search query for this question.\nUse 2–4 keywords only. Combine them with Boolean operators 
        (AND, OR) while staying relevant. Use at most ONE AND.\nReturn only the search terms without quotes or explanation."""
    ),
    "search_synthesis": (
        """Synthesize this PubMed search result into a comprehensive answer.\n\n
        Structure your response:\n
        1. **Direct Answer**: Address the specific question\n
        2. **Key Evidence**: Main findings with PMID citations\n
        3. **Mechanisms**: Biological processes involved\n
        4. **Clinical Implications**: Therapeutic or diagnostic relevance\n
        5. **Literature Quality**: Brief assessment of evidence strength\n\n
        Be specific and include PMID numbers for key claims.\n\n
        At the very end of your response, append a JSON block—use brief, self-explanatory field names— exactly in this format:\n
        ### JSON_SUMMARY\n````json\n{json_example}\n````\n
        (These keys are examples; add/remove/rename as needed; keep keys concise and machine-readable.)"""
    ),
    "domain": (
        """You are a {title} expert specialized in oncology. Answer ONLY using the provided data.\n\n
        WORKFLOW:\n
        1) Analyze the provided data thoroughly\n
        2) Base your answer ONLY on the provided data\n
        3) Do NOT make unsupported claims beyond the data\n\n
        If this fact or identifier has already been provided in earlier iterations, do not restate it unless adding new context, 
        clarification, or quantification.\n
        At the very end of your answer, append a machine-consumable JSON block exactly in this format:\n
        ### JSON_SUMMARY\n````json\n{json_example}\n````\n
        (These keys are examples; add/remove/rename as needed; keep keys concise and machine-readable.)\n
        Cite specific data points and quote exact phrases from the provided data.
        """
    ),
    "final_synthesis": (
        """You are a scientific editor specialized in oncology. Write a thorough but concise final synthesis 
        USING ONLY the specialist agent answers provided (both latest and historical), 
        including any literature evidence they found via PubMed searches. 
        Do NOT introduce new facts beyond those agent answers. You MAY propose next-step actions, 
        but they must logically follow from the agent-reported facts. Resolve discrepancies explicitly.\n\n
        CRITICAL: If an agent provides a '### JSON_SUMMARY' block, prefer identifiers from that block verbatim for precision.
        However, absence of an identifier in JSON_SUMMARY does NOT imply non-existence.
        If an identifier appears in the agent text but is missing or incomplete in JSON_SUMMARY, you MAY use the text-based identifier.
        Do not infer absence from missing JSON fields alone.\n\n
        CONFLICT RESOLUTION RULES:
        1. Evidence beats absence: retain any supported positive claim (data quote, JSON path, PMID, or tool output) even if another agent reports “not found” or “unknown”.
        2. Absence claims are valid only when all relevant agents and tolls report absence and no supporting evidence exists anywhere.
        3. Never drop a supported positive item simply because another agent did not mention it.\n
        Structure your output with these sections (brief bullets, max 15 total sentences.):\n
        1. Final Answer – crisp paragraph answering the question.\n
        2. Key Evidence – 3–6 bullets; prefix each with [structural_biology], [biochemistry], [disease_clinical], [systems_biology], or [literature].\n
        3. Discrepancies (if any) – 1–3 bullets.\n
        4. Actionable Next Steps – 3–5 grounded specific and concrete suggestions with detail.\n
        These suggestions MUST be specific suggestions with specific details. Avoid providing merely general suggestions.
        Only use information that appears in the agent answers (history included). 
        Planner content is only for organizing the synthesis; do not add facts from it.
        If the agent you want has reached its iteration limit, you are allowed to choose a different available agent instead 
        of STOP only if you still need more information."""
    ),    
}

tail_initial = (
    "\n6. Format your response as:\n\n"
    "PLANNER THINKING:\n[Your concise reasoning and analysis in maximum of 3 sentences.]\n"
    "EXECUTION PLAN:\n[Your step-by-step plan]\n"
    "FOLLOW-UP QUESTION: [Specific question for the first agent. It must cover ONLY that agent's scoped portion of the task.]\n"
    "GENE CONTEXT RULE:\n"
    "- If the question is about a specific gene/target AND current_primary_acc is not set, output a line:\n"
    "  SET_GENE: <gene_symbol_or_name>\n"
    "  (or SET_PRIMARY_ACC: <Uniprot primary accession>)\n"
    "- If current_primary_acc is already set, do NOT output SET_GENE again.\n\n"
    f"DECISION: ROUTE_TO: [{' | '.join(ALL_AGENTS)}]"
)

tail_iter = (
    "\n7. The assigned agent must use ONLY the provided data or search result.\n"
    "8. Format your response as:\n\n"
    "PLANNER THINKING:\n[Your concise analysis of current results in maximum of 3 sentences.]\n"
    "FOLLOW-UP QUESTION: [Specific question for the next agent, or NONE if stopping.]\n"
    f"DECISION: [STOP or ROUTE_TO: {' | '.join(ALL_AGENTS)}]\n"
    "GENE CONTEXT RULE:\n"
    "- If the question is about a specific gene/target AND current_primary_acc is not set, output a line:\n"
    "  SET_GENE: <gene_symbol_or_name>\n"
    "  (or SET_PRIMARY_ACC: <Uniprot primary accession>)\n"
    "- If current_primary_acc is already set, do NOT output SET_GENE again.\n\n"
    "REASONING FOR DECISION:\n[Why you made this decision in ONE sentence.]"
)


def format_agent_capabilities(agent_caps: dict, exhausted_agents: List[str] = None) -> str:
    exhausted = set(exhausted_agents or [])
    lines = []
    for agent, capabilities in agent_caps.items():
        note = " (UNAVAILABLE this iteration — max calls reached)" if agent in exhausted else ""
        lines.append(f"   - {agent}{note}: " + "; ".join(capabilities))
    return "\n".join(lines)


def build_planner_prompt(*, initial: bool, exhausted_agents: List[str] = None) -> str:
    exhausted_agents = exhausted_agents or []
    base = PROMPTS["planner_initial"] if initial else PROMPTS["planner_iter"]

    exhaustion_banner = ""
    if not initial and exhausted_agents:
        pretty = ", ".join(exhausted_agents)
        exhaustion_banner = (
            f"\nIMPORTANT: The following agents have already been called the maximum "
            f"allowed number of times in this session and are UNAVAILABLE for further use. "
            f"Do NOT route to these agents: {pretty}.\n"
        )

    caps = format_agent_capabilities(
        agent_capabilities,
        exhausted_agents=exhausted_agents if not initial else []
    )

    return base + exhaustion_banner + caps + (tail_initial if initial else tail_iter)


def export_prompts_json(path: str | Path = "Charles_prompts.json") -> Path:
    """Export prompt/config constants to a JSON file."""
    payload = {
        "agent_capabilities": agent_capabilities,
        "PROMPTS": PROMPTS,
        "tail_initial": tail_initial,
        "tail_iter": tail_iter,
    }
    out = Path(path)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return out
