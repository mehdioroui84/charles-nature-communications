"""Chat controller for memory routing and heavy graph execution."""

import os
import re

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.errors import GraphRecursionError

from ..data_access import load_primer
from ..llm import get_active_llm
from ..logging_utils import logger
from ..models import AgentResponse, GraphState, GraphStateManager
from ..prompts import ALL_AGENTS, agent_capabilities
from ..settings import PRIMER_PATH
from ..stitched_locator import default_stitched_path
from .memory import ChatMemory, MEMORY_ANSWERER_PROMPT, MEMORY_CLASSIFIER_PROMPT


class ChatController:
    def __init__(self, graph_factory):
        self.graph = graph_factory()
        self.mem = ChatMemory()
        self.last_user_question = None
        self.last_answer = None
        try:
            self.fast_llm = get_active_llm(temperature=0.0)
        except Exception:
            self.fast_llm = None

    def _memory_digest(self, k_final: int = 5, k_per_agent: int = 3) -> str:
        finals = self.mem.last_finals(k_final)
        merged = self.mem.merged_history()
        parts = []
        if finals:
            parts.append("### FINAL_ANSWERS_RECENT")
            for i, fa in enumerate(finals, 1):
                parts.append(f"- FINAL[{i}]: {fa}")
        parts.append("\n### AGENT_HISTORY_SNAPSHOTS")
        for agent, lst in merged.items():
            parts.append(f"- AGENT: {agent}")
            for d in lst[-k_per_agent:]:
                ans = (d.get("answer") or "").strip()
                if not ans:
                    continue
                block = ""
                if "### JSON_SUMMARY" in ans:
                    try:
                        block = ans.split("### JSON_SUMMARY", 1)[1].strip()
                    except Exception:
                        block = ""
                parts.append(f"  • ANSWER_SNIPPET: {ans[:300000]}")
                if block:
                    parts.append(f"  • JSON_SUMMARY_BLOCK:\n{block[:300000]}")
        return "\n".join(parts)

    def _memory_classify(self, q: str, digest: str) -> str:
        if not self.fast_llm:
            return "NEED_HEAVY"
        msg = f"QUESTION:\n{q}\n\nCONVERSATION_DIGEST:\n{digest}"
        resp = self.fast_llm.invoke([
            SystemMessage(content=MEMORY_CLASSIFIER_PROMPT),
            HumanMessage(content=msg),
        ])
        label = (resp.content or "").strip().splitlines()[0].strip().upper()
        return "MEMORY_ENOUGH" if "MEMORY_ENOUGH" in label else "NEED_HEAVY"

    def _memory_answer(self, q: str, digest: str) -> str:
        if not self.fast_llm:
            return "Not found in memory."
        msg = f"QUESTION:\n{q}\n\nCONVERSATION_DIGEST:\n{digest}"
        resp = self.fast_llm.invoke([
            SystemMessage(content=MEMORY_ANSWERER_PROMPT),
            HumanMessage(content=msg),
        ])
        return (resp.content or "").strip()

    def _is_safe_light_recall(self, question: str) -> bool:
        """
        Light path is allowed only for explicit recall/clarification of prior answers.
        Everything else should go heavy.
        """
        q = (question or "").lower().strip()
        if not q:
            return False
        return any(
            re.search(p, q)
            for p in [
                r"\b(what did you say|what did you mention)\b",
                r"\b(repeat|restate|remind me)\b",
                r"\b(summarize|summary)\s+(your|the)\s+(last|previous)\s+answer\b",
                r"\b(in|from)\s+your\s+(last|previous)\s+answer\b",
                r"\bclarify\s+your\s+(last|previous)\s+answer\b",
            ]
        )

    def _has_concrete_topic(self, question: str) -> bool:
        """
        Heuristic for whether the user provided concrete topical content in this turn.
        """
        q = (question or "").lower()
        if not q:
            return False

        topic_patterns = [
            r"\b(pubmed|clinicaltrials?\.gov|clinical trials?)\b",
            r"\b(gene|protein|target|mutation|variant|moa|mechanism|compound|candidate|drug|druggable|cavity|pocket|structure|pathway|biomarker|cancer|disease)\b",
            r"\b([a-z]{2,}\d+[a-z0-9]*)\b",  # e.g., cd14, krasg12c-like tokens
            r"\b(vb-201|ic14)\b",
        ]
        return any(re.search(p, q) for p in topic_patterns)

    def _looks_context_dependent(self, question: str) -> bool:
        q = (question or "").lower()
        return bool(
            re.search(
                r"\b(that|it|those|them|this|these|then tell me|first and then)\b",
                q,
            )
        )

    def _augment_with_recent_context(self, question: str) -> str:
        # Only augment if the turn is truly ambiguous:
        # references to prior turn + no concrete topic in current message.
        if not self._looks_context_dependent(question):
            return question
        if self._has_concrete_topic(question):
            return question
        if not (self.last_user_question or self.last_answer):
            return question

        context_bits = []
        if self.last_user_question:
            context_bits.append(f"Previous user question: {self.last_user_question}")
        if self.last_answer:
            context_bits.append(f"Previous assistant answer: {self.last_answer[:1200]}")

        if not context_bits:
            return question

        return (
            f"{question}\n\n"
            "CONTEXT FROM PREVIOUS EXCHANGE (use to resolve references like 'that/it'):\n"
            + "\n".join(context_bits)
        )

    def _meta_agent_tool_answer(self, question: str):
        """
        Return a deterministic response ONLY for explicit meta questions
        about agent names/capabilities/tools. Otherwise return None.
        """
        q = (question or "").strip().lower()
        if not q:
            return None

        # Very strict patterns to avoid hijacking normal domain questions
        # that merely mention an agent name (e.g. "use search agent to ...").
        is_meta = any(
            re.search(p, q)
            for p in [
                r"\b(name|list)\s+(the\s+)?agents\b",
                r"\b(what|which)\s+agents?\s+do\s+you\s+(have|support)\b",
                r"\b(what|which)\s+agents?\s+are\s+(available|accessible)\b",
                r"\bwhich\s+agent\s+(has|can\s+use|uses|supports)\b",
                r"\bwhat\s+agent\s+(has|can\s+use|uses|supports)\b",
                r"\bagent\s+capabilit(y|ies)\b",
                r"\bagent\s+tools?\b",
                r"\bwhich\s+agent\b.*\bclinicaltrials\.gov\b",
                r"\bclinicaltrials?\.gov\b.*\bwhich\s+agent\b",
            ]
        )
        if not is_meta:
            return None

        mentions_ctgov = ("clinicaltrial.gov" in q) or ("clinicaltrials.gov" in q)

        lines = ["Available agents and capabilities:"]
        for name in ALL_AGENTS:
            caps = agent_capabilities.get(name, [])
            cap_text = "; ".join(caps) if caps else "No capability text defined."
            lines.append(f"- {name}: {cap_text}")

        if mentions_ctgov:
            ctgov_agents = [
                name
                for name, caps in agent_capabilities.items()
                if any("ClinicalTrials.gov" in c for c in caps)
            ]
            if ctgov_agents:
                lines.append("")
                lines.append(
                    "ClinicalTrials.gov capability is currently associated with: "
                    + ", ".join(ctgov_agents)
                    + "."
                )
            else:
                lines.append("")
                lines.append(
                    "No agent is currently annotated with ClinicalTrials.gov capability in agent_capabilities."
                )

        return "\n".join(lines)

    def _seed_state(self, q: str, file_path, use_primer: bool = False) -> GraphState:
        fp = file_path or self.mem.last_file_path() or default_stitched_path()
        if not os.path.exists(fp):
            raise FileNotFoundError(f"Stitched file not found: {fp}")

        s = GraphState(user_question=q, file_path=fp)
        s.use_primer = bool(use_primer)
        s.primer_text = load_primer(PRIMER_PATH) if s.use_primer else ""
        hist = self.mem.merged_history()
        if hist:
            s.responses_history = {ag: [AgentResponse(**d) for d in lst] for ag, lst in hist.items()}
        finals = self.mem.last_finals()
        if finals:
            s.current_plan = "PRIOR: Use historical answers when synthesizing.\n" + "\n\n".join(finals)
        return s

    def run(self, question: str, file_path=None, use_primer: bool = False) -> GraphState:
        GraphStateManager.update_state(self._seed_state(question, file_path, use_primer=use_primer))
        try:
            result = self.graph.invoke(GraphStateManager.get_current_state(), config={"recursion_limit": 30})
        except GraphRecursionError:
            state = GraphStateManager.get_current_state()
            state.final = True
            state.next_agent = None
            stitched = [f"[{name}] {ar.answer}" for name, ar in (state.responses or {}).items()]
            preface = "Max iteration/recursion limit reached. Synthesizing with available information:\n\n"
            state.final_answer = preface + ("\n\n".join(stitched) if stitched else "(no agent answers available)")
            logger.log_final_summary({
                "user_question": state.user_question,
                "iteration_count": state.iteration_count,
                "agent_iteration_counts": state.agent_iteration_counts,
                "responses": state.responses,
                "critique_status": state.critique_status.model_dump() if state.critique_status else None,
                "final_answer": state.final_answer,
            })
            self.mem.push(state)
            return state

        if not isinstance(result, GraphState):
            try:
                result = GraphState(**dict(result))
            except Exception:
                result = GraphStateManager.get_current_state()

        self.mem.push(result)
        return result

    def answer(self, question: str, file_path=None, use_primer: bool = False) -> str:
        meta_answer = self._meta_agent_tool_answer(question)
        if meta_answer is not None:
            self.last_user_question = question
            self.last_answer = meta_answer
            return meta_answer

        effective_question = self._augment_with_recent_context(question)

        # Lean routing policy:
        # - LIGHT only for explicit safe recall questions
        # - HEAVY for everything else (default)
        if self._is_safe_light_recall(question):
            digest = self._memory_digest()
            decision = self._memory_classify(effective_question, digest)
            if decision == "MEMORY_ENOUGH":
                answer_text = self._memory_answer(effective_question, digest)
                # Safety fallback: if memory answer is weak/empty, run heavy.
                if answer_text and "not found in memory" not in answer_text.lower():
                    self.last_user_question = question
                    self.last_answer = answer_text
                    return answer_text

        state = self.run(effective_question, file_path, use_primer=use_primer)
        answer_text = state.final_answer or "(no final answer produced)"
        self.last_user_question = question
        self.last_answer = answer_text
        return answer_text
