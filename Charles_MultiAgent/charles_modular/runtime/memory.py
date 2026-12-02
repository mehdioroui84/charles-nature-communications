"""Conversation memory structures and helper prompts."""

from typing import Dict, List

from ..models import GraphState


class ChatMemory:
    def __init__(self):
        self.turns = []

    def push(self, state: GraphState):
        rh = {a: [ar.model_dump() for ar in lst] for a, lst in (state.responses_history or {}).items()}
        self.turns.append({
            "question": state.user_question,
            "final_answer": state.final_answer,
            "responses_history": rh,
            "planner_trace": [{"stage": t.stage, "decision": t.decision} for t in (state.planner_thinking or [])],
            "file_path": state.file_path,
        })

    def merged_history(self) -> Dict[str, List[dict]]:
        merged: Dict[str, List[dict]] = {}
        for t in self.turns:
            for ag, lst in (t.get("responses_history") or {}).items():
                merged.setdefault(ag, []).extend(lst)
        return merged

    def last_file_path(self):
        for t in reversed(self.turns):
            if t.get("file_path"):
                return t["file_path"]
        return None

    def last_finals(self, k=3) -> List[str]:
        finals = [t["final_answer"] for t in self.turns if t.get("final_answer")]
        return finals[-k:]


MEMORY_CLASSIFIER_PROMPT = (
    "You are a strict classifier.\n"
    "You will be given a QUESTION and a CONVERSATION_DIGEST.\n"
    "Decide whether the digest contains enough information to FULLY answer the question.\n\n"
    "Rules:\n"
    "- If the answer is present in the digest, output exactly: MEMORY_ENOUGH\n"
    "- If not present or requires new retrieval/search, output exactly: NEED_HEAVY\n"
    "- Output ONLY one of these two labels. No extra text."
)

MEMORY_ANSWERER_PROMPT = (
    "You answer ONLY using the provided CONVERSATION_DIGEST.\n"
    "If the answer is not explicitly present in the digest, reply exactly: Not found in memory.\n"
    "Be concise."
)
