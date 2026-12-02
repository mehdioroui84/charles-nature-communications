"""Base agent implementation."""

import json
from typing import Any, Dict, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from ..llm import get_active_llm
from ..logging_utils import logger
from ..models import AgentResponse, GraphState, GraphStateManager

class BaseAgent:
    def __init__(self, agent_name: str):
        self.agent_name = agent_name
        self.llm = get_active_llm(temperature=0.0)

    def _log_interaction(self, state: GraphState, response_content: str, stage: str):
        question = state.current_question or state.user_question
        logger.log_agent_io(self.agent_name.upper(), question, response_content, stage)

    def _get_retry_count(self, state: GraphState) -> int:
        if self.agent_name in state.responses:
            return state.responses[self.agent_name].retry_count + 1
        return 0

    def _update_state_response(
        self,
        state: GraphState,
        response_content: str,
        pubmed_searches: List[str] = None,
        tool_usage: List[Dict[str, Any]] = None,
        tool_outputs: Dict[str, Any] = None,
        *,
        op_failed: bool = False,
        error: Optional[str] = None,
    ):
        retry_count = self._get_retry_count(state)
        agent_response = AgentResponse(
            agent_name=self.agent_name,
            answer=response_content,
            status="fail",  # stays fail until CritiqueAgent passes
            op_failed=op_failed,
            error=error,
            sources=[self.agent_name],
            tool_usage=tool_usage or [],
            tool_outputs=tool_outputs or {},
            retry_count=retry_count,
            pubmed_searches=pubmed_searches or [],
        )
        state.responses[self.agent_name] = agent_response
        state.responses_history.setdefault(self.agent_name, []).append(agent_response)
    
        # track who just answered
        state.last_agent = self.agent_name
    
        GraphStateManager.update_state(state)
        return state

    def _format_tool_used_line(self, tool_usage: Optional[List[Dict[str, Any]]]) -> str:
        if not tool_usage:
            return "- TOOL_USED: None"

        labels = []
        for item in tool_usage:
            tool_name = str(item.get("tool", "")).strip()
            if tool_name and tool_name not in labels:
                labels.append(tool_name)

        return f"- TOOL_USED: {', '.join(labels)}" if labels else "- TOOL_USED: None"

    def _ensure_tool_used_line(
        self, response_content: str, tool_usage: Optional[List[Dict[str, Any]]]
    ) -> str:
        lines = [
            line
            for line in (response_content or "").rstrip().splitlines()
            if not (
                line.strip().upper().startswith("- TOOL_USED:")
                or line.strip().upper().startswith("TOOL_USED:")
            )
        ]
        text = "\n".join(lines).rstrip()
        return f"{text}\n\n{self._format_tool_used_line(tool_usage)}" if text else self._format_tool_used_line(tool_usage)

    def _run_with_data(
        self,
        system_msg: str,
        data: dict,
        state: GraphState,
        domain_label: str,
        *,
        tool_usage: Optional[List[Dict[str, Any]]] = None,
        tool_outputs: Optional[Dict[str, Any]] = None,
    ) -> GraphState:
        """Common invoke-and-log path for domain agents (retry or normal)."""
        # Only true retries if planner set "RETRY - ..." 
        is_retry = state.current_plan.startswith(("RETRY - ", "RETRY_NEEDED"))
    
        if is_retry:
            input_text = (
                f"RETRY REQUEST - Previous response failed fact-checking.\n"
                f"FAILURE REASON: {state.current_plan}\n\n"
                f"Question: {state.current_question or state.user_question}\n\n"
                f"Available {domain_label} data: {json.dumps(data, indent=2)}\n\n"
                "INSTRUCTIONS: Answer using ONLY information directly found in the provided data. Do not make unsupported claims."
            )
        else:
            input_text = (
                f"Question: {state.current_question or state.user_question}\n\n"
                f"Available {domain_label} data: {json.dumps(data, indent=2)}\n\n"
                "Provide a detailed answer with specific citations from the provided data only."
            )
    
        stage = "RETRY" if is_retry else "ANALYSIS"
        # # ===================== DEBUG: EXACT AGENT PROMPT =====================
        # print("\n" + "=" * 100)
        # print(f"[DEBUG PROMPT → AGENT: {self.agent_name}]")
        # print(f"[DEBUG DOMAIN LABEL]: {domain_label}")
        # print("\n--- SYSTEM MESSAGE ---")
        # print(system_msg)
        # print("\n--- HUMAN MESSAGE ---")
        # print(input_text)
        # print("=" * 100 + "\n")
        # # =====================================================================
        resp = self.llm.invoke([SystemMessage(content=system_msg), HumanMessage(content=input_text)])
        response_content = self._ensure_tool_used_line(resp.content, tool_usage)
        self._log_interaction(state, response_content, stage)
        return self._update_state_response(
            state,
            response_content,
            tool_usage=tool_usage,
            tool_outputs=tool_outputs,
        )

# =============================================================================
# PLANNER PAYLOAD BUILDERS
# =============================================================================
