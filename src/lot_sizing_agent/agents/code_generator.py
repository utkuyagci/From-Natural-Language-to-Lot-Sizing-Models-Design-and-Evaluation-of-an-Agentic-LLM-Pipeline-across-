import json
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from ..config import settings, get_llm, extract_token_count
from ..graph.state import AgentState

SYSTEM_PROMPT = """You are an expert Pyomo programmer. You will receive a structured mathematical
formulation of a lot sizing problem and must write complete, self-contained Python
code to solve it.

Coding rules:
1. Use Pyomo with HiGHS solver:
   from pyomo.environ import (ConcreteModel, Var, Objective, Constraint,
                               Binary, NonNegativeReals, minimize, value,
                               SolverFactory)
   solver = SolverFactory('appsi_highs')
   results = solver.solve(model, tee=False)

2. Always print these two lines to stdout:
   print(f"STATUS: {results.solver.termination_condition}")
   print(f"OBJECTIVE: {value(model.obj):.6f}")

3. For ELSP (common-cycle) problems:
   from scipy.optimize import minimize_scalar
   import numpy as np
   # Implement T_lower bound (machine load constraint), then minimize cost(T)
   # over [T_lower, 10*T_lower]
   print(f"STATUS: optimal")
   print(f"OBJECTIVE: {min_cost:.6f}")

4. Variable naming convention:
   - model.y[t] or model.y[i,t]: setup binary
   - model.x[t] or model.x[i,t]: production quantity
   - model.I[t] or model.I[i,t]: inventory
   - model.B[t] or model.B[i,t]: backlog (if applicable)

5. Index sets use 0-based Python ranges matching the formulation.

6. Always include an inventory balance constraint for every item, every period.
   The first period uses initial inventory = 0.

7. For big-M linking: model.link = Constraint(model.T, rule=lambda m,t: m.x[t] <= M * m.y[t])

8. Declare the model completely before adding constraints.
   Use ConcreteModel (not AbstractModel).

9. If the solver returns infeasible or unbounded, still print STATUS then exit.

10. Set solver options:
    solver.options['time_limit'] = {mip_time_limit}
    solver.options['mip_rel_gap'] = {mip_rel_gap}

11. Wrap the solve in try/except to catch unexpected errors and print STATUS: error.

Return ONLY the Python code. No markdown fences. No prose."""


def _build_system_prompt() -> str:
    """
    Fill the solver budgets from settings. Plain replacement rather than
    str.format because the prompt contains literal braces (f-string examples,
    Pyomo lambdas) that format() would try to interpret.
    """
    return (
        SYSTEM_PROMPT
        .replace("{mip_time_limit}", str(settings.SOLVER_TIMEOUT_S))
        .replace("{mip_rel_gap}", str(settings.MIP_REL_GAP))
    )


def code_generator_node(state: AgentState, config: RunnableConfig) -> dict:
    llm = get_llm(settings.CODEGEN_MODEL)

    formulation = state.get("formulation")
    if not formulation:
        return {"error": "No formulation available for code generation"}

    messages = [
        SystemMessage(content=_build_system_prompt()),
        HumanMessage(
            content=(
                f"Generate Python solver code for this lot sizing formulation:\n\n"
                f"{json.dumps(formulation, indent=2)}"
            )
        ),
    ]

    response = llm.invoke(messages, config=config)
    code = response.content.strip()

    # Strip markdown fences if model adds them
    if code.startswith("```"):
        lines = code.split("\n")
        # Remove first line (```python or ```) and last line (```)
        code = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])

    token_usage = dict(state.get("token_usage") or {})
    token_usage["codegen"] = extract_token_count(response)

    return {
        "generated_code": code,
        "token_usage": token_usage,
    }
