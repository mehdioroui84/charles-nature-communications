"""Search agent implementation."""

import json
from typing import Optional, Tuple

from langchain_core.messages import HumanMessage, SystemMessage

from ..helpers import _summarize_pubmed_result_text, first_line
from ..models import GraphState
from ..prompts import PROMPTS
from ..tools import search_pubmed
from .base import BaseAgent

class SearchAgent(BaseAgent):
    def __init__(self):
        super().__init__("search_agent")

    def _create_search_query(self, question: str) -> str:
        messages = [SystemMessage(content=PROMPTS["search_query"]), HumanMessage(content=question)]
        response = self.llm.invoke(messages)
        query = response.content.strip().replace('"', "").replace("'", "")
        return first_line(query)

    def _execute_search(self, query: str, state: GraphState) -> Tuple[str, bool, Optional[str]]:
        try:
            result = search_pubmed(query, max_results=200)
            if "No PubMed articles found" in result or not result.strip():
                return "No relevant literature found.", False, None
            return result, True, None
        except Exception as e:
            return f"Search failed: {str(e)}", False, str(e)

    def _synthesize_result(self, question: str, search_result: str, success: bool, query: str) -> str:
        if not success:
            return (
                f"Literature search was unsuccessful for {query}: {search_result}\n\n### JSON_SUMMARY\n````json\n"
                + json.dumps({"pmids": [], "query": query, "status": "no_results"}, indent=2)
                + "\n````"
            )
        json_example = json.dumps(
            {
                "pmids": ["list of PMID numbers actually cited"],
                "query": "the exact PubMed query used",
                "status": "success",
                "mechanisms": ["biological mechanisms"],
                "clinical_implications": ["diagnostic/therapeutic insights"],
                "biomarkers": ["genes, proteins, markers"],
                "therapeutics": ["drugs, inhibitors, compounds"],
            },
            indent=2,
        )
        system_msg = PROMPTS["search_synthesis"].format(json_example=json_example)
        user_msg = f"Question: {question}\n\nSearch Result:\n{search_result}"
        response = self.llm.invoke([SystemMessage(content=system_msg), HumanMessage(content=user_msg)])
        return response.content

    def __call__(self, state: GraphState) -> GraphState:
        question = state.current_question or state.user_question
        query = self._create_search_query(question)
        search_result, success, exec_error = self._execute_search(query, state)
        tool_usage = [{"tool": "PubMed", "status": "used", "query": query}]
        tool_outputs = {"PubMed": {"query": query, "result": search_result}}

        op_failed = (not success) or ("No PubMed articles found" in search_result)
        error_msg = exec_error or (f"No PubMed results for query: {query}" if op_failed else None)

        synthesis = self._ensure_tool_used_line(
            self._synthesize_result(question, search_result, success, query),
            tool_usage,
        )

        summary = _summarize_pubmed_result_text(search_result, query) if success else f"Search failed for query: {query}"
        self._log_interaction(state, summary, "SEARCH_COMPLETE")
        self._log_interaction(state, synthesis, "SYNTHESIS")

        state = self._update_state_response(
            state,
            synthesis,
            [query],
            tool_usage=tool_usage,
            tool_outputs=tool_outputs,
            op_failed=op_failed,
            error=error_msg,
        )
        state.responses["search_agent"].pubmed_raw = search_result
        return state
