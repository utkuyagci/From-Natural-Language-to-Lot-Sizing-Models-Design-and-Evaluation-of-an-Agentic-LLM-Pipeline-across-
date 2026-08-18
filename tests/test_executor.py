"""Tests for the executor node (subprocess-based code runner)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from lot_sizing_agent.agents.executor import executor_node
from lot_sizing_agent.graph.state import AgentState


def _make_state(code: str) -> AgentState:
    return {
        "messages": [],
        "user_input": "",
        "problem_type": None,
        "needs_clarification": False,
        "clarification_questions": [],
        "clarification_answers": {},
        "formulation": None,
        "generated_code": code,
        "execution_result": None,
        "debug_count": 0,
        "max_debug_attempts": 3,
        "known_optimal": None,
        "optimality_gap_pct": None,
        "langfuse_trace_id": None,
        "token_usage": {},
        "final_answer": None,
        "error": None,
    }


def test_executor_success():
    code = 'print("STATUS: optimal")\nprint("OBJECTIVE: 42.500000")\n'
    state = _make_state(code)
    result = executor_node(state, config={})
    er = result["execution_result"]
    assert er["success"] is True
    assert abs(er["objective_value"] - 42.5) < 1e-6
    assert er["solver_status"] == "optimal"


def test_executor_error():
    code = "raise ValueError('test error')"
    state = _make_state(code)
    result = executor_node(state, config={})
    er = result["execution_result"]
    assert er["success"] is False
    assert er["solver_status"] == "error"


def test_executor_no_code():
    state = _make_state("")
    result = executor_node(state, config={})
    er = result["execution_result"]
    assert er["success"] is False
