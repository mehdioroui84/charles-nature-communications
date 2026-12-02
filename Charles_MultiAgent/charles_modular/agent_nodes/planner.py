"""Planner agent and planning helpers."""

import json
import os
import re
from typing import Dict, List, Optional, Tuple

import pandas as pd
from langchain_core.messages import HumanMessage, SystemMessage

from ..data_access import get_agent_data
from ..helpers import parse_set_gene, sanitize_input, stitched_path_for_acc
from ..llm import get_active_llm
from ..logging_utils import logger
from ..models import GraphState, GraphStateManager, PlannerThinking
from ..prompts import ALL_AGENTS, PROMPTS, build_planner_prompt
from ..settings import UNIPROT_CSV_PATH
from .base import BaseAgent

_UNIPROT_DF = None

def planner_payload_initial(state: GraphState, full_data: dict, history_payload: dict) -> str:
    return json.dumps(
        {
            "question": state.user_question,
            "available_data_sections": list(full_data.get("sections", {}).keys()),
            "available_specialists": ALL_AGENTS,
            "current_plan": state.current_plan,
            "current_gene_symbol": state.current_gene_symbol,
            "current_primary_acc": state.current_primary_acc,
            "current_file_path": state.file_path,
            "planner_trace": [
                {"stage": t.stage, "decision": t.decision, "next_action": t.next_action}
                for t in state.planner_thinking
            ],
            "latest_agent_answers": {k: v.answer for k, v in state.responses.items()},
            "agent_answer_history": history_payload,
            "critique_results": state.critique_status.model_dump() if state.critique_status else None,
            "iteration_count": state.iteration_count,
        }
    )

def planner_payload_iter(state: GraphState, history_payload: dict) -> str:
    return json.dumps(
        {
            "original_question": state.user_question,
            "current_question": state.current_question or state.user_question,
            "current_plan": state.current_plan,
            "current_gene_symbol": state.current_gene_symbol,
            "current_primary_acc": state.current_primary_acc,
            "current_file_path": state.file_path,
            "planner_trace": [
                {"stage": t.stage, "decision": t.decision, "next_action": t.next_action}
                for t in state.planner_thinking
            ],
            "latest_agent_answers": {k: v.model_dump() for k, v in state.responses.items()},
            "agent_answer_history": history_payload,
            "critique_results": state.critique_status.model_dump() if state.critique_status else None,
            "iteration_count": state.iteration_count,
            "agents_consulted_count": len(state.responses),
        }
    )

# =============================================================================
# CRITIQUE PARSER
# =============================================================================

def _get_uniprot_df() -> pd.DataFrame:
    global _UNIPROT_DF
    if _UNIPROT_DF is None:
        _UNIPROT_DF = pd.read_csv(UNIPROT_CSV_PATH)
    return _UNIPROT_DF

def resolve_primary_accession(name: str) -> Optional[str]:
    if not name or not isinstance(name, str) or not name.strip():
        return None

    df = _get_uniprot_df()

    # normalize to a clean token; gene symbols are usually exact tokens
    token = sanitize_input(name).strip()
    if not token:
        return None

    token_up = token.upper()

    # 1) EXACT primaryGeneName match (this fixes FBXW7 vs FBXW7-AS1)
    gene_col = df["primaryGeneName"].astype(str)
    exact_gene = gene_col.str.upper().eq(token_up)
    if exact_gene.any():
        return str(df.loc[exact_gene].iloc[0]["primaryAccession"])

    # 2) OPTIONAL: exact match on accession if user already gave an accession-like token
    acc_col = df["primaryAccession"].astype(str)
    exact_acc = acc_col.str.upper().eq(token_up)
    if exact_acc.any():
        return str(df.loc[exact_acc].iloc[0]["primaryAccession"])

    # 3) Fallback: substring contains (keep, but only after exact checks)
    token_low = token.lower()
    match_by_protein = df["recommendedProteinName"].astype(str).str.lower().str.contains(token_low, na=False)
    match_by_gene    = df["primaryGeneName"].astype(str).str.lower().str.contains(token_low, na=False)

    row = df[match_by_protein | match_by_gene]
    if row.empty:
        return None

    return str(row.iloc[0]["primaryAccession"])


def resolve_primary_accession_exact(name: str) -> Optional[str]:
    """Exact-only resolver (gene symbol or accession), no fuzzy fallback."""
    if not name or not isinstance(name, str) or not name.strip():
        return None
    token = sanitize_input(name).strip()
    if not token:
        return None

    token_up = token.upper()
    df = _get_uniprot_df()

    gene_col = df["primaryGeneName"].astype(str)
    exact_gene = gene_col.str.upper().eq(token_up)
    if exact_gene.any():
        return str(df.loc[exact_gene].iloc[0]["primaryAccession"])

    acc_col = df["primaryAccession"].astype(str)
    exact_acc = acc_col.str.upper().eq(token_up)
    if exact_acc.any():
        return str(df.loc[exact_acc].iloc[0]["primaryAccession"])

    return None

class PlannerAgent(BaseAgent):
    def __init__(self):
        super().__init__("planner")
        self.max_agent_iterations = 3

    def _history_payload(self, state: GraphState) -> dict:
        return {
            agent: [
                {
                    "turn": i + 1,
                    "answer": ar.answer,
                    "status": ar.status,
                    "retry": ar.retry_count,
                    "pubmed_searches": ar.pubmed_searches,
                    "op_failed": ar.op_failed,
                    "error": ar.error,
                }
                for i, ar in enumerate(lst)
            ]
            for agent, lst in state.responses_history.items()
        }

    def _extract_follow_up_question(self, response_text: str) -> Optional[str]:
        for line in (response_text or "").splitlines():
            if line.upper().startswith("FOLLOW-UP QUESTION:"):
                follow_up = line.split(":", 1)[1].strip()
                if follow_up and follow_up.upper() != "NONE":
                    return follow_up
                return None
        return None

    def _synthesize_final_answer(self, state: GraphState) -> str:
        latest_answers = {k: v.answer for k, v in state.responses.items()}
        history_payload = {
            agent: [
                {"turn": i + 1, "answer": ar.answer, "pubmed_searches": ar.pubmed_searches}
                for i, ar in enumerate(lst)
            ]
            for agent, lst in state.responses_history.items()
        }
        critique = state.critique_status.model_dump() if state.critique_status else None

        system_msg = PROMPTS["final_synthesis"]

        user_msg = json.dumps(
            {
                "question": state.user_question,
                "latest_agent_answers": latest_answers,
                "agent_answer_history": history_payload,
                "critique_summary": critique,
                "planner_plan": state.current_plan,
                "planner_trace": [
                    {"stage": t.stage, "decision": t.decision, "next_action": t.next_action}
                    for t in state.planner_thinking
                ],
            }
        )

        resp = self.llm.invoke([SystemMessage(content=system_msg), HumanMessage(content=user_msg)])
        return resp.content.strip()

    def _should_stop(self, state: GraphState, response_text: str) -> Tuple[bool, str]:
        if state.iteration_count == 0:
            return False, ""
        all_pass = (
            state.critique_status is not None
            and len(state.critique_status.agent_validations) > 0
            and all(v == "pass" for v in state.critique_status.agent_validations.values())
        )
        if "DECISION: STOP" in response_text:
            return True, "STOP (explicit decision)"
        if state.iteration_count >= 16:
            return True, "STOP (max iterations)"
        if all_pass and "ROUTE_TO:" not in response_text:
            return True, "STOP (all validations passed)"
        return False, ""

    def _get_retry_agent(self, state: GraphState) -> Tuple[Optional[str], str]:
        if not state.critique_status or state.critique_status.overall_validation != "failed":
            return None, ""
        failed_agents = [
            agent
            for agent, status in state.critique_status.agent_validations.items()
            if status == "fail" and state.agent_iteration_counts.get(agent, 0) < self.max_agent_iterations
        ]
        if not failed_agents:
            return None, ""
        retry_agent = failed_agents[0]
        failure_reason = "General data grounding issues"
        for reason in state.critique_status.failure_reasons:
            if retry_agent.lower() in reason.lower():
                failure_reason = reason
                break
        return retry_agent, failure_reason

    def _route_to_agent(self, response_text: str, state: GraphState) -> Tuple[Optional[str], Optional[str]]:

        if "FAST_ANSWER" in response_text:
            return None, None
        match = re.search(r"ROUTE_TO:\s*([A-Z0-9_]+)", response_text)
        if not match:
            return None, None

        requested = match.group(1).strip().lower()
        if requested not in ALL_AGENTS:
            return None, f"Unknown agent requested by planner: {requested}"

        current_count = state.agent_iteration_counts.get(requested, 0)
        if current_count >= self.max_agent_iterations:
            return (
                None,
                f"{requested} iteration limit reached ({current_count}/{self.max_agent_iterations})",
            )
        return requested, requested
        return None, None

    def _finalize_state(self, state: GraphState, reason: str) -> None:
        state.final = True
        state.next_agent = None
        try:
            state.final_answer = self._synthesize_final_answer(state)
        except Exception:
            stitched = [f"[{name}] {ar.answer}" for name, ar in state.responses.items()]
            state.final_answer = "Final synthesis (fallback):\n\n" + "\n\n".join(stitched)

        counts = state.agent_iteration_counts
        status = state.critique_status.overall_validation if state.critique_status else "pending"
        print("\n[FINAL AGENT USAGE SUMMARY]")
        for agent, count in counts.items():
            print(f" - {agent}: {count}")
        print(f"Overall status: {status}\n")
        
        logger.log_final_summary({
            "user_question": state.user_question,
            "iteration_count": state.iteration_count,
            "agent_iteration_counts": counts,
            "responses": state.responses,
            "critique_status": state.critique_status.model_dump() if state.critique_status else None,
            "final_answer": state.final_answer,
        })

    def _fast_answer(self, state: GraphState) -> str:
        """Planner-direct factual answer from stitched JSON."""
        full_data = get_agent_data(state.file_path, "full")
        llm = get_active_llm(temperature=0.0)
    
        sys = (
            "You answer ONLY using the provided JSON data. "
            "Do NOT use reasoning, no outside facts, no assumptions. "
            "If the answer is not explicitly present in the JSON, reply exactly: 'Not found in data.'"
        )
    
        user = f"QUESTION:\n{state.user_question}\n\nJSON_DATA:\n{json.dumps(full_data, indent=2)}"
    
        resp = llm.invoke([SystemMessage(content=sys), HumanMessage(content=user)])
        return resp.content.strip()

    def _infer_gene_from_question(self, text: str) -> Tuple[Optional[str], Optional[str]]:
        """
        Conservative fallback only when planner omitted SET_GENE:
        scan compact symbol-like tokens and resolve with exact matching only.
        """
        stop = {
            "THE", "AND", "FOR", "WITH", "FROM", "WHAT", "WHICH", "ABOUT", "IN", "ON",
            "CAN", "YOU", "PLEASE", "MOA", "FDA", "PUBMED", "CLINICAL", "TRIALS",
            "SEARCH", "LITERATURE", "REVIEW", "TARGET", "GENE", "PROTEIN", "DRUG",
            "DISCOVERY", "IMPORTANT", "GLIOBLASTOMA", "HOW", "SHOULD", "VALIDATE",
        }
        for tok in re.findall(r"\b[A-Za-z0-9-]{2,12}\b", text or ""):
            up = tok.upper()
            if up in stop:
                continue
            acc = resolve_primary_accession_exact(up)
            if acc:
                return up, acc
        return None, None

    def _abort_due_to_missing_gene_file(
        self,
        state: GraphState,
        planner_response: str,
        stage: str,
        reason: str,
    ) -> GraphState:
        self._log_interaction(state, planner_response, stage + " - OUTPUT")
        state.final = True
        state.next_agent = None
        state.final_answer = (
            "Unable to continue because the requested gene/accession could not be mapped to a run_1 stitched file.\n"
            f"Details: {reason}\n"
            "Please provide a different gene symbol/accession, or confirm the stitched file exists under chunk_*/run_1."
        )
        GraphStateManager.update_state(state)
        return state

    def __call__(self, state: GraphState) -> GraphState:
        full_data = get_agent_data(state.file_path, "full")
    
        exhausted_agents = [
            agent for agent in ALL_AGENTS
            if state.agent_iteration_counts.get(agent, 0) >= self.max_agent_iterations
        ]
        available_agents = [a for a in ALL_AGENTS if a not in exhausted_agents]
        history_payload = self._history_payload(state)
    
        if state.iteration_count == 0:
            system_msg = build_planner_prompt(initial=True, exhausted_agents=[])
            user_msg = planner_payload_initial(state, full_data, history_payload)
            stage = "INITIAL_PLANNING"
        else:
            system_msg = build_planner_prompt(initial=False, exhausted_agents=exhausted_agents)
            user_msg = planner_payload_iter(state, history_payload)
            stage = f"ITERATION_{state.iteration_count}"

        if state.use_primer is True and state.primer_text != "":
            primer_block = (
                "====================\n"
                "CHARLSE PRIMER (planning guidance only; NOT gene-specific evidence):\n"
                f"{state.primer_text}\n"
                "====================\n\n"
            )
            system_msg = primer_block + system_msg
    
        # Invoke planner
        self._log_interaction(state, "", stage + " - INPUT")
        #logger.log_agent_io("PLANNER_SYSTEM_PROMPT", "(system prompt)", system_msg, stage + " - SYSTEM_PROMPT") logging the primer 
        response = self.llm.invoke([SystemMessage(content=system_msg), HumanMessage(content=user_msg)])
        response_for_log = response.content
        # ----------------------------
        # NEW: planner-driven gene selection (one-time)
        # ----------------------------
        if not state.current_primary_acc:  # only if not already set
            gene, acc = parse_set_gene(response.content)
        
            # If planner provided accession directly, prefer it
            chosen_acc = acc
            chosen_gene = gene
        
            # Otherwise resolve accession from gene name/symbol
            if not chosen_acc and chosen_gene:
                chosen_acc = resolve_primary_accession(chosen_gene)

            # Conservative fallback if planner omitted SET_GENE but question clearly contains a symbol.
            if not chosen_acc and not chosen_gene:
                inferred_gene, inferred_acc = self._infer_gene_from_question(state.user_question)
                if inferred_acc:
                    chosen_gene = inferred_gene
                    chosen_acc = inferred_acc
        
            if chosen_acc:
                candidate_fp = stitched_path_for_acc(chosen_acc)
                if candidate_fp and os.path.exists(candidate_fp):
                    state.current_primary_acc = chosen_acc
                    state.current_gene_symbol = chosen_gene or state.current_gene_symbol
                    state.file_path = candidate_fp
                    if f"SET_PRIMARY_ACC: {chosen_acc}".upper() not in response_for_log.upper():
                        response_for_log += f"\nSET_PRIMARY_ACC: {chosen_acc}"
                    if state.current_gene_symbol and f"SET_GENE: {state.current_gene_symbol}".upper() not in response_for_log.upper():
                        response_for_log += f"\nSET_GENE: {state.current_gene_symbol}"
                else:
                    missing_hint = candidate_fp or "<not found in chunk_*/run_1>"
                    return self._abort_due_to_missing_gene_file(
                        state,
                        response_for_log,
                        stage,
                        f"Resolved accession {chosen_acc} but stitched file missing: {missing_hint}",
                    )
            elif chosen_gene:
                return self._abort_due_to_missing_gene_file(
                    state,
                    response_for_log,
                    stage,
                    f"Could not resolve primary accession for: {chosen_gene}",
                )
        response_text = response_for_log.upper()
        # ========= FAST ANSWER SHORT-CIRCUIT =========
        if "DECISION: FAST_ANSWER" in response_text:
            state.final = True
            state.next_agent = None
            state.final_answer = self._fast_answer(state)
            GraphStateManager.update_state(state)
            return state
        self._log_interaction(state, response_for_log, stage + " - OUTPUT")
    
        # Record planner thinking
        stage_name = "Initial Planning" if state.iteration_count == 0 else f"Review & Planning (Iteration {state.iteration_count})"
        planner_thought = PlannerThinking(stage=stage_name, reasoning=response_for_log, decision="", next_action="")
    
        # Update current plan/question
        if state.iteration_count == 0:
            state.current_plan = response.content
            state.current_question = self._extract_follow_up_question(response_for_log) or state.user_question
        else:
            next_question = self._extract_follow_up_question(response_for_log)
            if next_question:
                state.current_question = next_question
    
        # Stop condition?
        should_stop, stop_reason = self._should_stop(state, response_text)
        if should_stop:
            planner_thought.decision = stop_reason
            planner_thought.next_action = "End process - synthesize final answer"
            self._finalize_state(state, stop_reason)
            state.planner_thinking.append(planner_thought)
            GraphStateManager.update_state(state)
            return state
    
        # suggest retry, do NOT force it
        retry_agent, failure_reason = self._get_retry_agent(state)
        if retry_agent:
            # Make the retry explicit and immediate (no planner reroute drift)
            state.current_plan = (
                f"RETRY_NEEDED for {retry_agent} agent because it failed the fact-check due to: {failure_reason}."
            )
            # Respect per-agent cap
            cur = state.agent_iteration_counts.get(retry_agent, 0)
            if cur < self.max_agent_iterations:
                state.next_agent = retry_agent
                state.agent_iteration_counts[retry_agent] = cur + 1
                planner_thought.decision = f"RETRY {retry_agent}"
                planner_thought.next_action = (
                    f"Retry {retry_agent} specialist (iteration {cur + 1}/{self.max_agent_iterations})"
                )
                logger.log_agent_io(
                    "ORCHESTRATOR",
                    state.current_question or state.user_question,
                    (
                        f"Planner output may suggest another route, but retry override is active. "
                        f"FORCED NEXT AGENT: {retry_agent}. "
                        f"Reason: {failure_reason}"
                    ),
                    "RETRY_OVERRIDE",
                )
                state.planner_thinking.append(planner_thought)
                GraphStateManager.update_state(state)
                return state
            # If exhausted, continue below to normal routing/fallback
            
        # Planner-driven routing based on its output
        agent_name, counter_key = self._route_to_agent(response_text, state)
    
        # Fallback picker if planner output is missing/invalid or agent exhausted
        def _fallback_pick():
            can_use_search = state.iteration_count > 0
            candidate_order = [
                "biochemistry",
                "structural_biology",
                "disease_clinical",
                "systems_biology",
            ] + (["search_agent"] if can_use_search else [])
            remaining = [a for a in candidate_order if a in available_agents]
            return remaining[0] if remaining else None
    
        if agent_name and state.agent_iteration_counts.get(counter_key, 0) < self.max_agent_iterations:
            state.next_agent = agent_name
            cur = state.agent_iteration_counts.get(counter_key, 0)
            state.agent_iteration_counts[counter_key] = cur + 1
            planner_thought.decision = f"ROUTE_TO: {agent_name}"
            planner_thought.next_action = f"Consult {agent_name} specialist (iteration {cur + 1}/{self.max_agent_iterations})"
        elif agent_name and state.agent_iteration_counts.get(counter_key, 0) >= self.max_agent_iterations:
            nxt = _fallback_pick()
            if nxt:
                state.next_agent = nxt
                cur = state.agent_iteration_counts.get(nxt, 0)
                state.agent_iteration_counts[nxt] = cur + 1
                planner_thought.decision = f"ROUTE_TO: {nxt} (fallback; {agent_name} exhausted)"
                planner_thought.next_action = f"Consult {nxt} specialist (iteration {cur + 1}/{self.max_agent_iterations})"
            else:
                planner_thought.decision = "STOP (all agents exhausted or invalid)"
                planner_thought.next_action = "End process - synthesize final answer"
                self._finalize_state(state, planner_thought.decision)
        else:
            nxt = _fallback_pick()
            if nxt:
                state.next_agent = nxt
                cur = state.agent_iteration_counts.get(nxt, 0)
                state.agent_iteration_counts[nxt] = cur + 1
                planner_thought.decision = f"ROUTE_TO: {nxt} (fallback)"
                planner_thought.next_action = f"Consult {nxt} specialist (iteration {cur + 1}/{self.max_agent_iterations})"
            else:
                planner_thought.decision = "STOP (all agents exhausted or invalid)"
                planner_thought.next_action = "End process - synthesize final answer"
                self._finalize_state(state, "STOP (all agents exhausted)")
    
        state.planner_thinking.append(planner_thought)
        GraphStateManager.update_state(state)
        return state
