"""
Utility harness for running Pyomo models directly (not via subprocess).
Used by tests and internal validation. Production pipeline uses executor.py subprocess approach.
"""
from pyomo.environ import (
    ConcreteModel, Var, Objective, Constraint, Set,
    Binary, NonNegativeReals, minimize, value, SolverFactory,
)

from ..config import settings


def solve_uls(
    demands: list[float],
    setup_costs: list[float],
    prod_costs: list[float],
    holding_costs: list[float],
) -> dict:
    """Solve a single-item ULS problem. Returns dict with status and objective."""
    T = len(demands)
    M = sum(demands)

    model = ConcreteModel()
    model.T = Set(initialize=range(T))

    model.y = Var(model.T, within=Binary)
    model.x = Var(model.T, within=NonNegativeReals)
    model.I = Var(model.T, within=NonNegativeReals)

    model.obj = Objective(
        expr=sum(
            setup_costs[t] * model.y[t]
            + prod_costs[t] * model.x[t]
            + holding_costs[t] * model.I[t]
            for t in range(T)
        ),
        sense=minimize,
    )

    def inv_balance(m, t):
        prev_inv = m.I[t - 1] if t > 0 else 0.0
        return prev_inv + m.x[t] == demands[t] + m.I[t]

    model.inv = Constraint(model.T, rule=inv_balance)
    model.link = Constraint(model.T, rule=lambda m, t: m.x[t] <= M * m.y[t])
    model.end_inv = Constraint(expr=model.I[T - 1] == 0)

    solver = SolverFactory("appsi_highs")
    solver.options["time_limit"] = settings.SOLVER_TIMEOUT_S
    solver.options["mip_rel_gap"] = settings.MIP_REL_GAP
    results = solver.solve(model, tee=False)

    status = str(results.solver.termination_condition)
    obj = value(model.obj) if "optimal" in status.lower() else None
    return {"status": status, "objective": obj}
