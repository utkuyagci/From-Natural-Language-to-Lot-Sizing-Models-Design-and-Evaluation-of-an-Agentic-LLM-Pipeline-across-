from typing import TypedDict, Annotated, Optional
from langgraph.graph.message import add_messages


class MathFormulation(TypedDict):
    problem_type: str
    category: str
    horizon: int
    n_items: int
    n_scenarios: int
    variables: list[dict]
    parameters: dict
    objective: str
    constraints: list[str]
    big_m: Optional[float]
    notes: str


class ExecutionResult(TypedDict):
    success: bool
    objective_value: Optional[float]
    solver_status: str
    solve_time_s: float
    stdout: str
    stderr: str
    generated_code: str


class AgentState(TypedDict):
    # Conversation
    messages: Annotated[list, add_messages]
    user_input: str

    # Structured-instance input (benchmark libraries shipped as raw data files
    # rather than prose). When present, the graph routes to instance_interpreter
    # instead of the natural-language orchestrator/formulator stages.
    # Shape: {"instance", "source", "files_present", "parameters"} — see
    # adapters/clsp_loader.py. The numeric arrays under "parameters" are
    # authoritative and are merged into the formulation verbatim; no LLM ever
    # retypes them.
    instance_payload: Optional[dict]

    # Understanding
    problem_type: Optional[str]
    needs_clarification: bool
    clarification_questions: list[str]
    clarification_answers: dict[str, str]

    # Formulation
    formulation: Optional[MathFormulation]

    # Code generation & execution
    generated_code: Optional[str]
    execution_result: Optional[ExecutionResult]
    debug_count: int
    max_debug_attempts: int

    # Validation
    known_optimal: Optional[float]
    optimality_gap_pct: Optional[float]

    # Published lower bound on the true optimum, where one exists. An objective
    # below it is proof the formulation is wrong (not that the solve was good),
    # since no feasible solution can beat a valid bound. This is the only check
    # that catches a plausible-looking but unsound model: the solver still
    # reports "optimal" and the gap still looks reasonable.
    lower_bound: Optional[float]
    formulation_sound: Optional[bool]
    soundness_violation: Optional[str]

    # Observability
    langfuse_trace_id: Optional[str]
    token_usage: dict

    # Output
    final_answer: Optional[str]
    error: Optional[str]
