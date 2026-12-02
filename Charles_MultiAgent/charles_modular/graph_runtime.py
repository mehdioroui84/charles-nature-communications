"""Graph wiring and CLI runtime entrypoints."""

import os
import re
from typing import Optional

try:
    from IPython.display import Markdown, display
except Exception:
    Markdown = None

    def display(text):
        print(text)
from langgraph.graph import END, StateGraph

from .agent_nodes import CritiqueAgent, PlannerAgent, SearchAgent, build_domain_agents
from .llm import ACTIVE_LLM
from .logging_utils import logger
from .models import GraphState, GraphStateManager
from .runtime import ChatController
from .settings import LOG_DIR


def route_from_planner(state: GraphState) -> str:
    if state.final:
        return "end"
    return state.next_agent or "end"


def build_protein_analysis_graph():
    planner = PlannerAgent()
    critique = CritiqueAgent()
    search_agent = SearchAgent()
    domain_agents = build_domain_agents()

    graph = StateGraph(GraphState)
    graph.add_node("planner", planner)
    for name, agent in domain_agents.items():
        graph.add_node(name, agent)
    graph.add_node("search_agent", search_agent)
    graph.add_node("critique", critique)

    graph.set_entry_point("planner")

    conditional_targets = {name: name for name in domain_agents.keys()}
    conditional_targets["search_agent"] = "search_agent"
    conditional_targets["end"] = END
    graph.add_conditional_edges(
        "planner",
        route_from_planner,
        conditional_targets,
    )

    for name in domain_agents.keys():
        graph.add_edge(name, "critique")
    graph.add_edge("search_agent", "critique")
    graph.add_edge("critique", "planner")

    return graph.compile()


CTRL: Optional[ChatController] = None


def _acc_from_fp(fp: str) -> Optional[str]:
    if not fp:
        return None
    base = os.path.basename(fp)
    m = re.match(r"^([A-Z0-9]+)_stitched\.json$", base)
    return m.group(1) if m else None


def _effective_acc_for_logs_strict() -> str:
    st = GraphStateManager.get_current_state()
    if not st:
        raise RuntimeError("No GraphState available; cannot determine primary accession for log filename.")
    if st.current_primary_acc:
        return st.current_primary_acc
    acc = _acc_from_fp(st.file_path)
    if acc:
        return acc
    raise RuntimeError(
        f"Primary accession unresolved. current_primary_acc=None and cannot parse from file_path={st.file_path!r}. "
        "Refusing to save logs with an incorrect accession."
    )


def _save_run_logs(acc_for_log: str) -> None:
    os.makedirs(LOG_DIR, exist_ok=True)
    base = f"runlogs_{acc_for_log}_{ACTIVE_LLM}"
    pattern = re.compile(rf"^{re.escape(base)}_(\d+)\.txt$")
    max_idx = 0
    try:
        for name in os.listdir(LOG_DIR):
            m = pattern.match(name)
            if m:
                max_idx = max(max_idx, int(m.group(1)))
    except FileNotFoundError:
        pass
    next_idx = max_idx + 1
    log_path = os.path.join(LOG_DIR, f"{base}_{next_idx}.txt")
    print(f"\nSaving logs to {log_path} ...")
    logger.save_txt(log_path)


def _controller() -> ChatController:
    global CTRL
    if CTRL is None:
        CTRL = ChatController(build_protein_analysis_graph)
    return CTRL


def chat_once(user_text: str, file_path: str = "", use_primer: bool = False) -> str:
    return _controller().answer(user_text, file_path or None, use_primer=use_primer)


def run_chat() -> None:
    print("Type 'exit' or press ENTER on empty line to quit.\n")
    _controller()

    try:
        while True:
            q = input("User: ").strip()
            if not q or q.lower() == "exit":
                try:
                    acc_for_log = _effective_acc_for_logs_strict()
                except Exception as e:
                    print(f"\nNOT SAVING LOGS: {e}")
                    break

                _save_run_logs(acc_for_log)
                break

            out = chat_once(q, file_path=None, use_primer=False)
            # CLI runtime should always print plain text; notebook rendering is not reliable in terminal.
            print(out)

    except KeyboardInterrupt:
        try:
            acc_for_log = _effective_acc_for_logs_strict()
        except Exception as e:
            print(f"\nNOT SAVING LOGS: {e}")
        else:
            _save_run_logs(acc_for_log)


try:
    app = build_protein_analysis_graph()
except Exception:
    app = None


if __name__ == "__main__":
    run_chat()
