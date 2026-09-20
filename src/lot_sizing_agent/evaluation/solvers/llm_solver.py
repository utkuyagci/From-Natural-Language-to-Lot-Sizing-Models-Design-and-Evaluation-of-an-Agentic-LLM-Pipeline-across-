"""
Single-LLM baseline solver.

Sends the raw problem text to one LLM call, executes the returned Pyomo code
once (no retries), and records the result. Used to measure what the full
agent pipeline adds over a single model call.
"""
from __future__ import annotations

import re
import subprocess
import sys
import tempfile
import time
from typing import Optional

from langchain_core.messages import HumanMessage, SystemMessage

from ...config import settings, get_llm, extract_token_details
from ..metrics import optimality_gap
from .base import BaseSolver, BenchmarkResult

SYSTEM_PROMPT = """You are an expert operations researcher and Pyomo programmer specialising in lot sizing and production planning.
Given a natural-language problem description, write complete, self-contained Python code to solve it optimally.

Coding rules:
1. Use Pyomo with HiGHS solver:
   from pyomo.environ import (ConcreteModel, Var, Objective, Constraint,
                               Binary, NonNegativeReals, minimize, value,
                               SolverFactory)
   solver = SolverFactory('appsi_highs')
   results = solver.solve(model, tee=False)

2. Always print exactly these two lines to stdout:
   print(f"STATUS: {results.solver.termination_condition}")
   print(f"OBJECTIVE: {value(model.obj):.6f}")

3. For ELSP (Economic Lot Scheduling / common-cycle) problems:
   from scipy.optimize import minimize_scalar
   import numpy as np
   # Compute T_lower from machine-load constraint, minimise cost(T) over [T_lower, 10*T_lower]
   print(f"STATUS: optimal")
   print(f"OBJECTIVE: {min_cost:.6f}")

4. Variable naming:
   - model.y[t] or model.y[i,t]: setup binary
   - model.x[t] or model.x[i,t]: production quantity
   - model.I[t] or model.I[i,t]: inventory
   - model.B[t] or model.B[i,t]: backlog (if applicable)

5. Use 0-based index sets matching the problem description.

6. Always include an inventory balance constraint for every item and every period.
   Initial inventory = 0.

7. Big-M linking: model.link = Constraint(model.T, rule=lambda m,t: m.x[t] <= M * m.y[t])

8. Use ConcreteModel (not AbstractModel). Declare the full model before adding constraints.

9. Set solver options:
   solver.options['time_limit'] = {mip_time_limit}
   solver.options['mip_rel_gap'] = {mip_rel_gap}

10. Wrap the solve in try/except; on any error still print STATUS: error.

11. If the solver returns infeasible or unbounded, still print STATUS then exit.

Return ONLY the Python code. No markdown fences. No prose."""


def _extract_code(raw: str) -> str:
    if raw.startswith("```"):
        lines = raw.split("\n")
        inner = lines[1:-1] if lines[-1].strip() == "```" else lines[1:]
        return "\n".join(inner)
    return raw


def _run_code(code: str) -> tuple[bool, Optional[float], str, float]:
    """Execute Pyomo code, return (success, objective, solver_status, solve_time_s)."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write(code)
        tmp = f.name

    start = time.time()
    try:
        proc = subprocess.run(
            [sys.executable, tmp],
            capture_output=True,
            text=True,
            timeout=settings.SOLVER_TIMEOUT_S,
        )
        elapsed = time.time() - start
        stdout, timed_out = proc.stdout, False
        returncode = proc.returncode
    except subprocess.TimeoutExpired:
        elapsed = time.time() - start
        stdout, timed_out, returncode = "", True, -1

    status_match = re.search(r"STATUS:\s*(\S+)", stdout)
    obj_match = re.search(r"OBJECTIVE:\s*([\d.e+\-]+)", stdout)

    solver_status = status_match.group(1).lower() if status_match else (
        "timeout" if timed_out else "error"
    )
    objective_value = float(obj_match.group(1)) if obj_match else None

    success = (
        solver_status in ("optimal", "ok", "feasible")
        and objective_value is not None
        and returncode == 0
    )
    return success, objective_value, solver_status, round(elapsed, 3)


class LLMSolver(BaseSolver):
    name = "llm"

    def __init__(self, model: str | None = None, provider: str | None = None):
        self._model = model or settings.SINGLE_LLM_MODEL
        self._provider = provider or settings.SINGLE_LLM_PROVIDER
        self._cost_in = settings.SINGLE_LLM_COST_IN_PER_MTOK
        self._cost_out = settings.SINGLE_LLM_COST_OUT_PER_MTOK

    def solve(self, item: dict) -> BenchmarkResult:
        question = item["en_question"]
        known_optimal: Optional[float] = item.get("en_answer")

        llm = get_llm(self._model, provider=self._provider)
        system_prompt = (
            SYSTEM_PROMPT
            .replace("{mip_time_limit}", str(settings.SOLVER_TIMEOUT_S))
            .replace("{mip_rel_gap}", str(settings.MIP_REL_GAP))
        )
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=question),
        ]

        wall_start = time.time()
        try:
            response = llm.invoke(messages)
            llm_ok = True
        except Exception as e:
            total_time_s = time.time() - wall_start
            return BenchmarkResult(
                solver=self.name,
                instance_id=item.get("instance_id", "unknown"),
                problem_type=item.get("problem_type", "unknown"),
                category=item.get("category", "unknown"),
                complexity_tier=item.get("complexity_tier", 0),
                extensions=item.get("extensions", []),
                known_optimal=known_optimal,
                success=False,
                objective_value=None,
                optimality_gap_pct=None,
                solve_time_s=0.0,
                total_time_s=round(total_time_s, 3),
                input_tokens=0,
                output_tokens=0,
                n_llm_calls=1,
                debug_count=0,
                estimated_cost_usd=0.0,
                error=f"LLM call failed: {e}",
            )

        in_tok, out_tok = extract_token_details(response)
        cost = (in_tok * self._cost_in + out_tok * self._cost_out) / 1_000_000

        code = _extract_code(response.content.strip())
        success, objective_value, solver_status, solve_time_s = _run_code(code)
        total_time_s = time.time() - wall_start

        gap: Optional[float] = None
        if objective_value is not None and known_optimal is not None:
            gap = round(optimality_gap(objective_value, known_optimal), 4)

        return BenchmarkResult(
            solver=self.name,
            instance_id=item.get("instance_id", "unknown"),
            problem_type=item.get("problem_type", "unknown"),
            category=item.get("category", "unknown"),
            complexity_tier=item.get("complexity_tier", 0),
            extensions=item.get("extensions", []),
            known_optimal=known_optimal,
            success=success,
            objective_value=objective_value,
            optimality_gap_pct=gap,
            solve_time_s=solve_time_s,
            total_time_s=round(total_time_s, 3),
            input_tokens=in_tok,
            output_tokens=out_tok,
            n_llm_calls=1,
            debug_count=0,
            estimated_cost_usd=round(cost, 6),
            error=None if success else solver_status,
        )
