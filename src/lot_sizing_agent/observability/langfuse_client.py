"""
Langfuse 4.x observability — best practices:

- `get_langfuse_handler()` returns a CallbackHandler that auto-reads from env vars
  and nests under the current @observe context.
- `observe` decorator creates a parent trace for the full pipeline run.
- `get_client()` gives direct access for scoring / dataset operations.

Env vars read automatically by the Langfuse SDK (no explicit config needed):
  LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_BASE_URL
"""
from __future__ import annotations

from ..config import settings


def is_enabled() -> bool:
    return bool(settings.LANGFUSE_PUBLIC_KEY and settings.LANGFUSE_SECRET_KEY)


def get_langfuse_handler():
    """
    Returns a LangChain/LangGraph CallbackHandler.
    Auto-reads credentials from env vars; nests under any active @observe trace.
    Returns None if Langfuse is not configured.
    """
    if not is_enabled():
        return None
    try:
        from langfuse.langchain import CallbackHandler
        return CallbackHandler()
    except Exception as e:
        print(f"[langfuse] handler init failed: {e}")
        return None


def get_client():
    """
    Returns the global Langfuse client for scoring, datasets, and prompts.
    Returns None if Langfuse is not configured.
    """
    if not is_enabled():
        return None
    try:
        from langfuse import get_client as _get_client
        return _get_client()
    except Exception as e:
        print(f"[langfuse] client init failed: {e}")
        return None


def log_solution_scores(state: dict) -> None:
    """
    Log numeric solution metrics on the *current* trace (must be called
    inside an @observe-decorated function so there is an active trace).
    """
    client = get_client()
    if client is None:
        return

    trace_id = client.get_current_trace_id()
    if not trace_id:
        return

    try:
        execution_result = state.get("execution_result") or {}
        token_usage = state.get("token_usage") or {}

        scores: dict[str, float] = {
            "debug_iterations": float(state.get("debug_count", 0)),
            "solve_time_s": float(execution_result.get("solve_time_s", 0.0)),
            "success": 1.0 if execution_result.get("success") else 0.0,
            "formulator_tokens": float(token_usage.get("formulator", 0)),
            "codegen_tokens": float(token_usage.get("codegen", 0)),
            "debugger_tokens": float(token_usage.get("debugger", 0)),
            "total_tokens": float(sum(token_usage.values())),
        }
        gap = state.get("optimality_gap_pct")
        if gap is not None:
            scores["optimality_gap_pct"] = float(gap)

        for name, value in scores.items():
            client.create_score(trace_id=trace_id, name=name, value=value)

    except Exception as e:
        print(f"[langfuse] score logging failed: {e}")
