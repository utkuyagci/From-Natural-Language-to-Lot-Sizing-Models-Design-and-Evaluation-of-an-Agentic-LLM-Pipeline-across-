from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional, TypedDict


class BenchmarkResult(TypedDict):
    solver: str
    instance_id: str
    problem_type: str
    category: str
    complexity_tier: int
    extensions: list[str]
    known_optimal: Optional[float]
    success: bool
    objective_value: Optional[float]
    optimality_gap_pct: Optional[float]
    solve_time_s: float         # time Pyomo solver ran
    total_time_s: float         # wall-clock from call to return
    input_tokens: int
    output_tokens: int
    n_llm_calls: int
    debug_count: int
    estimated_cost_usd: float
    error: Optional[str]


class BaseSolver(ABC):
    name: str = "base"

    @abstractmethod
    def solve(self, item: dict) -> BenchmarkResult:
        """Run one dataset item and return a BenchmarkResult."""
        ...
