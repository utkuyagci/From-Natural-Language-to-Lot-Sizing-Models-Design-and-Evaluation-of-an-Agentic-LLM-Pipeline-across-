from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from .state import AgentState
from ..agents.orchestrator import orchestrator_node
from ..agents.clarifier import clarifier_node
from ..agents.formulator import formulator_node
from ..agents.code_generator import code_generator_node
from ..agents.executor import executor_node
from ..agents.debugger import debugger_node
from ..agents.validator import validator_node
from ..agents.reporter import reporter_node
from ..config import settings


def _route_after_orchestrator(state: AgentState) -> str:
    if state.get("error"):
        return "reporter"
    if state.get("needs_clarification"):
        return "clarifier"
    return "formulator"


def _route_after_executor(state: AgentState) -> str:
    result = state.get("execution_result")
    if result and result.get("success"):
        return "validator"
    debug_count = state.get("debug_count", 0)
    max_attempts = state.get("max_debug_attempts", settings.MAX_DEBUG_ATTEMPTS)
    if debug_count < max_attempts:
        return "debugger"
    return "reporter"


def build_graph(checkpointer=None) -> StateGraph:
    workflow = StateGraph(AgentState)

    workflow.add_node("orchestrator", orchestrator_node)
    workflow.add_node("clarifier", clarifier_node)
    workflow.add_node("formulator", formulator_node)
    workflow.add_node("code_generator", code_generator_node)
    workflow.add_node("executor", executor_node)
    workflow.add_node("debugger", debugger_node)
    workflow.add_node("validator", validator_node)
    workflow.add_node("reporter", reporter_node)

    workflow.add_edge(START, "orchestrator")
    workflow.add_conditional_edges(
        "orchestrator",
        _route_after_orchestrator,
        {"clarifier": "clarifier", "formulator": "formulator", "reporter": "reporter"},
    )
    workflow.add_edge("clarifier", "orchestrator")
    workflow.add_edge("formulator", "code_generator")
    workflow.add_edge("code_generator", "executor")
    workflow.add_conditional_edges(
        "executor",
        _route_after_executor,
        {"validator": "validator", "debugger": "debugger", "reporter": "reporter"},
    )
    workflow.add_edge("debugger", "executor")
    workflow.add_edge("validator", "reporter")
    workflow.add_edge("reporter", END)

    return workflow.compile(checkpointer=checkpointer)


def make_initial_state(
    user_input: str,
    known_optimal: float | None = None,
    max_debug_attempts: int = settings.MAX_DEBUG_ATTEMPTS,
) -> AgentState:
    return {
        "messages": [],
        "user_input": user_input,
        "problem_type": None,
        "needs_clarification": False,
        "clarification_questions": [],
        "clarification_answers": {},
        "formulation": None,
        "generated_code": None,
        "execution_result": None,
        "debug_count": 0,
        "max_debug_attempts": max_debug_attempts,
        "known_optimal": known_optimal,
        "optimality_gap_pct": None,
        "langfuse_trace_id": None,
        "token_usage": {},
        "final_answer": None,
        "error": None,
    }
