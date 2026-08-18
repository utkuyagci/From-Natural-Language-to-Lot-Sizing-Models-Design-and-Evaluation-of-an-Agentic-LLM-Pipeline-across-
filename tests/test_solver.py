"""Validates HiGHS solver returns the known optimal for the first ULS problem (1754.49)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from lot_sizing_agent.solvers.pyomo_runner import solve_uls


def test_uls_known_optimal():
    demands = [29, 49, 49, 80, 69, 31]
    setup_costs = [130, 124, 135, 144, 94, 148]
    prod_costs = [2.49, 4.95, 3.05, 4.64, 4.59, 2.82]
    holding_costs = [1.46, 2.68, 2.97, 2.92, 1.28, 2.79]

    result = solve_uls(demands, setup_costs, prod_costs, holding_costs)
    assert result["status"].lower() in ("optimal", "ok"), f"Status: {result['status']}"
    assert abs(result["objective"] - 1754.49) < 0.5, f"Objective: {result['objective']}"
