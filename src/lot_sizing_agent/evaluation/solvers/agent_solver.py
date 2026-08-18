from __future__ import annotations

import time
import uuid
from typing import Optional

from ...config import settings
from ...graph.pipeline import build_graph, make_initial_state
from ...observability.langfuse_client import (
    get_langfuse_handler,
    log_solution_scores,
)
from ..metrics import optimality_gap
from .base import BaseSolver, BenchmarkResult

# Approximate per-million-token pricing (input, output) by model
_MODEL_COSTS: dict[str, tuple[float, float]] = {
    "deepseek/deepseek-v4-flash": (
        settings.SINGLE_LLM_COST_IN_PER_MTOK,
        settings.SINGLE_LLM_COST_OUT_PER_MTOK,
    ),
    # Legacy Claude models kept for reference
    "claude-haiku-4-5-20251001": (0.80, 4.0),
    "claude-sonnet-4-6": (3.0, 15.0),
    "claude-opus-4-8": (15.0, 75.0),
}
_FALLBACK_COST = (
    settings.SINGLE_LLM_COST_IN_PER_MTOK,
    settings.SINGLE_LLM_COST_OUT_PER_MTOK,
)

# Which model each node uses (mirrors settings defaults)
_NODE_MODELS = {
    "orchestrator": lambda: settings.ORCHESTRATOR_MODEL,
    "formulator": lambda: settings.FORMULATOR_MODEL,
    "instance_interpreter": lambda: settings.FORMULATOR_MODEL,
    "codegen": lambda: settings.CODEGEN_MODEL,
    "debugger": lambda: settings.DEBUGGER_MODEL,
}

# Approximate input share of combined token counts for these workloads
_INPUT_RATIO = 0.75


def _estimate_cost(token_usage: dict[str, int]) -> tuple[int, int, float]:
    """Returns (approx_input_tokens, approx_output_tokens, cost_usd)."""
    total_in = total_out = 0
    cost = 0.0
    for node, count in token_usage.items():
        model = _NODE_MODELS.get(node, lambda: None)()
        in_rate, out_rate = _MODEL_COSTS.get(model or "", _FALLBACK_COST)
        in_tok = int(count * _INPUT_RATIO)
        out_tok = count - in_tok
        total_in += in_tok
        total_out += out_tok
        cost += (in_tok * in_rate + out_tok * out_rate) / 1_000_000
    return total_in, total_out, round(cost, 6)


class AgentSolver(BaseSolver):
    name = "agent"

    def __init__(self):
        self._graph = build_graph()

    def solve(self, item: dict) -> BenchmarkResult:
        from ..benchmark import describe_item, resolve_instance_payload

        question = item.get("en_question") or describe_item(item)
        known_optimal: Optional[float] = item.get("en_answer")
        instance_payload = resolve_instance_payload(item)

        callbacks = []
        handler = get_langfuse_handler()
        if handler:
            callbacks.append(handler)

        run_config: dict = {"configurable": {"thread_id": str(uuid.uuid4())}}
        if callbacks:
            run_config["callbacks"] = callbacks

        initial_state = make_initial_state(
            user_input=question,
            known_optimal=known_optimal,
            formulation=item.get("formulation"),
            instance_payload=instance_payload,
            lower_bound=item.get("lower_bound"),
        )

        wall_start = time.time()
        try:
            final_state = self._graph.invoke(initial_state, config=run_config)
        except Exception as e:
            final_state = {**initial_state, "error": str(e)}
        total_time_s = time.time() - wall_start

        log_solution_scores(final_state)

        execution_result = final_state.get("execution_result") or {}
        token_usage: dict[str, int] = final_state.get("token_usage") or {}
        debug_count: int = final_state.get("debug_count", 0)

        # Guaranteed LLM calls before any debugging, by entry path:
        #   pre-built formulation -> codegen only
        #   raw instance payload  -> instance_interpreter + codegen
        #   prose                 -> orchestrator + formulator + codegen
        if item.get("formulation"):
            base_calls = 1
        elif instance_payload:
            base_calls = 2
        else:
            base_calls = 3
        n_llm_calls = base_calls + debug_count

        in_tok, out_tok, cost = _estimate_cost(token_usage)

        objective_value = execution_result.get("objective_value")
        gap: Optional[float] = None
        if objective_value is not None and known_optimal is not None:
            gap = round(optimality_gap(objective_value, known_optimal), 4)

        return BenchmarkResult(
            solver=self.name,
            problem_type=item.get("problem_type", "unknown"),
            category=item.get("category", "unknown"),
            known_optimal=known_optimal,
            success=execution_result.get("success", False),
            objective_value=objective_value,
            optimality_gap_pct=gap,
            lower_bound=item.get("lower_bound"),
            formulation_sound=final_state.get("formulation_sound"),
            soundness_violation=final_state.get("soundness_violation"),
            solve_time_s=execution_result.get("solve_time_s", 0.0),
            total_time_s=round(total_time_s, 3),
            input_tokens=in_tok,
            output_tokens=out_tok,
            n_llm_calls=n_llm_calls,
            debug_count=debug_count,
            estimated_cost_usd=cost,
            error=final_state.get("error"),
        )
