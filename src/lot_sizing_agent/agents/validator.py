from langchain_core.runnables import RunnableConfig

from ..graph.state import AgentState

# Relative tolerance when comparing against a published lower bound. Bounds are
# published to ~5 decimal places and solvers carry their own numeric slack, so
# only a violation clearly beyond float noise counts as unsound.
_LB_REL_TOLERANCE = 1e-6


def compute_optimality_gap(found: float, optimal: float) -> float:
    if abs(optimal) < 1e-9:
        return 0.0 if abs(found) < 1e-9 else float("inf")
    return abs(found - optimal) / abs(optimal) * 100.0


def check_lower_bound(objective: float, lower_bound: float) -> tuple[bool, str | None]:
    """
    A valid lower bound cannot be beaten by any feasible solution. An objective
    below it therefore proves the *model* is wrong — relaxed or missing
    constraints — rather than proving the solve was good.

    This is the only check that catches an unsound formulation: the solver still
    reports "optimal", execution still succeeds, and the optimality gap still
    looks plausible. Note the converse is NOT an error signal: beating the
    published *best-known* value is legitimate and expected on this library,
    since modern solvers outperform the heuristics those values were produced
    with in the 1990s and 2000s.
    """
    slack = abs(lower_bound) * _LB_REL_TOLERANCE
    if objective < lower_bound - slack:
        shortfall_pct = (lower_bound - objective) / abs(lower_bound) * 100.0
        return False, (
            f"objective {objective:.6f} is below the published lower bound "
            f"{lower_bound:.6f} by {shortfall_pct:.4f}% — no feasible solution can "
            f"beat a valid bound, so the formulation is unsound (likely a missing "
            f"or relaxed constraint)"
        )
    return True, None


def validator_node(state: AgentState, config: RunnableConfig) -> dict:
    execution_result = state.get("execution_result")
    if not execution_result or not execution_result.get("success"):
        return {}

    objective_value = execution_result.get("objective_value")
    updates: dict = {}

    lower_bound = state.get("lower_bound")
    if lower_bound is not None and objective_value is not None:
        sound, violation = check_lower_bound(objective_value, lower_bound)
        updates["formulation_sound"] = sound
        updates["soundness_violation"] = violation

    known_optimal = state.get("known_optimal")
    if known_optimal is not None and objective_value is not None:
        gap = compute_optimality_gap(objective_value, known_optimal)
        updates["optimality_gap_pct"] = round(gap, 4)

    return updates
