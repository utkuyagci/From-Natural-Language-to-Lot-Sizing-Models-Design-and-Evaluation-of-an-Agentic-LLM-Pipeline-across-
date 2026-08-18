from scipy.optimize import minimize_scalar
import numpy as np


def solve_elsp_common_cycle(
    demand_rates: list[float],
    prod_rates: list[float],
    setup_costs: list[float],
    holding_costs: list[float],
    setup_times: list[float],
) -> tuple[float, float]:
    """
    Solve ELSP under the common-cycle assumption.
    Returns (T_star, min_average_cost).
    """
    rho = sum(d / p for d, p in zip(demand_rates, prod_rates))
    if rho >= 1.0:
        raise ValueError(f"System is infeasible: machine load rho={rho:.4f} >= 1")

    sum_st = sum(setup_times)
    T_lower = sum_st / (1.0 - rho)

    def avg_cost(T: float) -> float:
        if T <= 0:
            return float("inf")
        return sum(
            s / T + h * (p - d) * d * T / (2.0 * p)
            for s, h, p, d in zip(setup_costs, holding_costs, prod_rates, demand_rates)
        )

    result = minimize_scalar(avg_cost, bounds=(T_lower, 10.0 * T_lower), method="bounded")
    T_star = max(result.x, T_lower)
    return T_star, avg_cost(T_star)
