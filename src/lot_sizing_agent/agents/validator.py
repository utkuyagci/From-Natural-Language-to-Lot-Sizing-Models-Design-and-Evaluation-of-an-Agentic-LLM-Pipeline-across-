from langchain_core.runnables import RunnableConfig

from ..graph.state import AgentState


def compute_optimality_gap(found: float, optimal: float) -> float:
    if abs(optimal) < 1e-9:
        return 0.0 if abs(found) < 1e-9 else float("inf")
    return abs(found - optimal) / abs(optimal) * 100.0


def validator_node(state: AgentState, config: RunnableConfig) -> dict:
    execution_result = state.get("execution_result")
    if not execution_result or not execution_result.get("success"):
        return {}

    known_optimal = state.get("known_optimal")
    objective_value = execution_result.get("objective_value")

    if known_optimal is not None and objective_value is not None:
        gap = compute_optimality_gap(objective_value, known_optimal)
        return {"optimality_gap_pct": round(gap, 4)}

    return {}
