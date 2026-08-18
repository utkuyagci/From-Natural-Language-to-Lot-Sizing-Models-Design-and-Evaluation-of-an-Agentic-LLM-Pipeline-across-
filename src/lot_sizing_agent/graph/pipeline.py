from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from .state import AgentState, MathFormulation
from ..agents.orchestrator import orchestrator_node
from ..agents.clarifier import clarifier_node
from ..agents.formulator import formulator_node
from ..agents.instance_interpreter import instance_interpreter_node
from ..agents.code_generator import code_generator_node
from ..agents.executor import executor_node
from ..agents.debugger import debugger_node
from ..agents.validator import validator_node
from ..agents.reporter import reporter_node
from ..config import settings


def _route_from_start(state: AgentState) -> str:
    """
    Three entry paths:

    - instance_payload: a benchmark instance loaded from raw data files. The
      orchestrator/formulator stages exist to recover structure from prose and
      have nothing to do here, so instance_interpreter replaces them.
    - formulation: caller already knows the exact model; go straight to code.
    - otherwise: a free-text problem, the original natural-language path.
    """
    if state.get("instance_payload"):
        return "instance_interpreter"
    if state.get("formulation"):
        return "code_generator"
    return "orchestrator"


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
    workflow.add_node("instance_interpreter", instance_interpreter_node)
    workflow.add_node("code_generator", code_generator_node)
    workflow.add_node("executor", executor_node)
    workflow.add_node("debugger", debugger_node)
    workflow.add_node("validator", validator_node)
    workflow.add_node("reporter", reporter_node)

    workflow.add_conditional_edges(
        START,
        _route_from_start,
        {
            "orchestrator": "orchestrator",
            "instance_interpreter": "instance_interpreter",
            "code_generator": "code_generator",
        },
    )
    workflow.add_conditional_edges(
        "orchestrator",
        _route_after_orchestrator,
        {"clarifier": "clarifier", "formulator": "formulator", "reporter": "reporter"},
    )
    workflow.add_edge("clarifier", "orchestrator")
    workflow.add_edge("formulator", "code_generator")
    workflow.add_conditional_edges(
        "instance_interpreter",
        lambda s: "reporter" if s.get("error") else "code_generator",
        {"code_generator": "code_generator", "reporter": "reporter"},
    )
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
    formulation: MathFormulation | None = None,
    instance_payload: dict | None = None,
    lower_bound: float | None = None,
) -> AgentState:
    """
    instance_payload: a benchmark instance loaded from raw data files (see
      adapters/clsp_loader.py). Routes to instance_interpreter instead of the
      natural-language stages.
    formulation: caller already knows the exact model; routes straight to
      code_generator.
    lower_bound: published bound on the true optimum; an objective below it
      means the formulation is unsound (see validator).

    `user_input` is still stored for traceability even when the run is driven
    by a payload rather than prose.
    """
    return {
        "messages": [],
        "user_input": user_input,
        "instance_payload": instance_payload,
        "problem_type": formulation.get("problem_type") if formulation else None,
        "needs_clarification": False,
        "clarification_questions": [],
        "clarification_answers": {},
        "formulation": formulation,
        "generated_code": None,
        "execution_result": None,
        "debug_count": 0,
        "max_debug_attempts": max_debug_attempts,
        "known_optimal": known_optimal,
        "optimality_gap_pct": None,
        "lower_bound": lower_bound,
        "formulation_sound": None,
        "soundness_violation": None,
        "langfuse_trace_id": None,
        "token_usage": {},
        "final_answer": None,
        "error": None,
    }
