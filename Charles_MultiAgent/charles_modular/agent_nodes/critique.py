"""Critique agent and response parser."""

import json
from typing import Dict, List, Optional, Tuple

from langchain_core.messages import HumanMessage, SystemMessage

from ..data_access import get_agent_data
from ..logging_utils import logger
from ..models import CritiqueResult, GraphState, GraphStateManager
from ..prompts import PROMPTS
from .base import BaseAgent

def parse_critique(text: str, known_agents: List[str]) -> Tuple[Dict[str, str], List[str], str]:
    agent_validations: Dict[str, str] = {}
    failure_reasons: List[str] = []
    overall_pass = True
    lines = text.splitlines()
    current: Optional[str] = None

    for i, raw in enumerate(lines):
        line = raw.strip()
        up = line.upper()
        if up.startswith("AGENT:"):
            ag = up.replace("AGENT:", "").strip().lower()
            current = ag if ag in known_agents else None
        elif current and "FACT CHECK:" in up:
            if "PASS" in up:
                agent_validations[current] = "pass"
            elif "FAIL" in up:
                agent_validations[current] = "fail"
                overall_pass = False
                reason = raw
                for nxt in lines[i + 1 : i + 4]:
                    if nxt.strip() and not nxt.strip().upper().startswith("AGENT:"):
                        reason += "\n" + nxt
                    else:
                        break
                failure_reasons.append(f"{current}: {reason}")
            current = None

    for ag in known_agents:
        agent_validations.setdefault(ag, "pass")

    return agent_validations, failure_reasons, ("passed" if overall_pass else "failed")

# =============================================================================
# AGENT IMPLEMENTATIONS
# =============================================================================
UNIPROT_CSV_PATH = "/Users/suorouji/OneDrive - Inside MD Anderson/projects/llm/cansar_agent/Data/uniprot_sprot_human.csv"
_UNIPROT_DF = None

class CritiqueAgent(BaseAgent):
    def __init__(self):
        super().__init__("critique")

    def _build_agent_evidence(self, response) -> dict:
        evidence = {
            "tool_usage": response.tool_usage,
            "tool_outputs": response.tool_outputs,
        }
        if response.pubmed_searches:
            evidence["pubmed_searches"] = response.pubmed_searches
        if response.pubmed_raw is not None:
            evidence["pubmed_raw"] = response.pubmed_raw
        if response.ctgov_raw is not None:
            evidence["ctgov_raw"] = response.ctgov_raw
        return evidence

    def __call__(self, state: GraphState) -> GraphState:
        full_data = get_agent_data(state.file_path, "full")

        # Only critique the latest agent's answer if available
        to_check = (
            {state.last_agent: state.responses[state.last_agent]}
            if state.last_agent and state.last_agent in state.responses
            else state.responses
        )

        evidence_payload = {
            "stitched_json": full_data,
            "agent_tool_outputs": {
                agent_name: self._build_agent_evidence(agent_response)
                for agent_name, agent_response in to_check.items()
            },
        }

        user_msg = (
            f"Question: {state.current_question or state.user_question}\n\n"
            f"AGENT RESPONSES TO CHECK:\n{json.dumps({k: v.model_dump() for k, v in to_check.items()}, indent=2)}\n\n"
            f"AVAILABLE EVIDENCE TO VERIFY AGAINST:\n{json.dumps(evidence_payload, indent=2)}\n\n"
            "Check each agent response for grounding in either the stitched JSON data or any attached allowed tool outputs."
        )
        messages = [SystemMessage(content=PROMPTS["critique"]), HumanMessage(content=user_msg)]
        response = self.llm.invoke(messages)

        # Parse validations only for the agents we passed in
        vals, reasons, overall = parse_critique(response.content, list(to_check.keys()))
        critique_result = CritiqueResult(
            overall_validation=overall, agent_validations=vals, failure_reasons=reasons
        )
        state.critique_status = critique_result
        state.iteration_count += 1
        state.critique_reasoning.append(response.content)
        logger.log_critique_reasoning(
            response.content, f"Overall: {overall} | Individual: {vals}"
        )
        GraphStateManager.update_state(state)
        return state
