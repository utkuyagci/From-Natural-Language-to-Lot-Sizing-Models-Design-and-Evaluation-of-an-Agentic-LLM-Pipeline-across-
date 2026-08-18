from langchain_core.runnables import RunnableConfig

from ..graph.state import AgentState


def reporter_node(state: AgentState, config: RunnableConfig) -> dict:
    formulation = state.get("formulation") or {}
    execution_result = state.get("execution_result") or {}
    token_usage = state.get("token_usage") or {}

    problem_type = formulation.get("problem_type") or state.get("problem_type") or "Unknown"
    category = formulation.get("category", "unknown")
    horizon = formulation.get("horizon", "?")
    n_items = formulation.get("n_items", "?")

    objective_str = formulation.get("objective", "N/A")
    constraints = formulation.get("constraints", [])
    constraints_str = "\n    ".join(f"- {c}" for c in constraints[:5])
    if len(constraints) > 5:
        constraints_str += f"\n    ... and {len(constraints) - 5} more"

    solver_status = execution_result.get("solver_status", "N/A")
    obj_value = execution_result.get("objective_value")
    obj_str = f"{obj_value:.6f}" if obj_value is not None else "N/A"
    solve_time = execution_result.get("solve_time_s", 0.0)

    known_optimal = state.get("known_optimal")
    known_str = f"{known_optimal:.6f}" if known_optimal is not None else "N/A"

    gap = state.get("optimality_gap_pct")
    gap_str = f"{gap:.4f}%" if gap is not None else "N/A"

    lower_bound = state.get("lower_bound")
    lb_str = f"{lower_bound:.6f}" if lower_bound is not None else "N/A"

    sound = state.get("formulation_sound")
    if sound is None:
        soundness_str = "not checked (no published lower bound)"
    elif sound:
        soundness_str = "OK (objective respects the published lower bound)"
    else:
        soundness_str = f"FAILED — {state.get('soundness_violation')}"

    debug_count = state.get("debug_count", 0)
    max_debug = state.get("max_debug_attempts", 3)

    formulator_tokens = token_usage.get("formulator", 0)
    codegen_tokens = token_usage.get("codegen", 0)
    debugger_tokens = token_usage.get("debugger", 0)
    orchestrator_tokens = token_usage.get("orchestrator", 0)
    interpreter_tokens = token_usage.get("instance_interpreter", 0)
    total_tokens = sum(token_usage.values())

    error = state.get("error")
    error_section = f"\nError: {error}\n" if error else ""

    report = f"""
=== LOT SIZING SOLUTION REPORT ===

Problem Type: {problem_type}
Category:     {category}
Horizon:      {horizon} periods | Items: {n_items}
{error_section}
Mathematical Model:
  Objective:       {objective_str}
  Key constraints:
    {constraints_str}

Solution:
  Status:          {solver_status}
  Objective Value: {obj_str}
  Known Optimal:   {known_str}
  Lower Bound:     {lb_str}
  Optimality Gap:  {gap_str}
  Formulation:     {soundness_str}
  Solver Time:     {solve_time}s

Debug Iterations:  {debug_count}/{max_debug}

Token Usage:
  orchestrator={orchestrator_tokens} | formulator={formulator_tokens}
  instance_interpreter={interpreter_tokens}
  codegen={codegen_tokens} | debugger={debugger_tokens}
  total={total_tokens}
""".strip()

    if execution_result.get("generated_code"):
        report += f"\n\n--- Generated Code ---\n{execution_result['generated_code']}"

    return {"final_answer": report}
