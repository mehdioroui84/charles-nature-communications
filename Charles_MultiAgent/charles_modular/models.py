"""State and response models."""

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

# =============================================================================
# PYDANTIC MODELS
# =============================================================================

class AgentResponse(BaseModel):
    agent_name: str
    answer: str
    status: Literal["pass", "fail"] = "fail"  # updated by CritiqueAgent later
    op_failed: bool = False  # tool error / empty output
    error: Optional[str] = None
    sources: List[str] = Field(default_factory=list)
    tool_usage: List[Dict[str, Any]] = Field(default_factory=list)
    tool_outputs: Dict[str, Any] = Field(default_factory=dict)
    retry_count: int = 0
    pubmed_searches: List[str] = Field(default_factory=list)
    pubmed_raw: Optional[str] = None
    ctgov_raw: Optional[dict] = None
    
class CritiqueResult(BaseModel):
    overall_validation: Literal["passed", "failed"]
    agent_validations: Dict[str, str] = Field(default_factory=dict)
    failure_reasons: List[str] = Field(default_factory=list)

class PlannerThinking(BaseModel):
    stage: str
    reasoning: str
    decision: str
    next_action: str

class GraphState(BaseModel):
    user_question: str
    current_plan: str = ""
    current_question: str = ""
    planner_thinking: List[PlannerThinking] = Field(default_factory=list)
    responses: Dict[str, AgentResponse] = Field(default_factory=dict)
    responses_history: Dict[str, List[AgentResponse]] = Field(default_factory=dict)
    critique_status: Optional[CritiqueResult] = None
    critique_reasoning: List[str] = Field(default_factory=list)
    final: bool = False
    iteration_count: int = 0
    agent_iteration_counts: Dict[str, int] = Field(default_factory=dict)
    file_path: str = "data/P17844_DDX5_stitched.json"
    next_agent: Optional[str] = None
    final_answer: Optional[str] = None
    last_agent: Optional[str] = None 
    current_gene_symbol: Optional[str] = None
    current_primary_acc: Optional[str] = None
    use_primer: bool = False
    primer_text: str = ""

# =============================================================================
# GRACEFUL FALLBACK HANDLER
# =============================================================================

class GraphStateManager:
    """Manages state persistence for graceful fallback handling."""

    _current_state = None

    @classmethod
    def update_state(cls, state: GraphState):
        cls._current_state = state

    @classmethod
    def get_current_state(cls) -> Optional[GraphState]:
        return cls._current_state
