import json
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from ..config import settings, get_llm, extract_token_count
from ..graph.state import AgentState, MathFormulation

SYSTEM_PROMPT = """You are an expert mathematical programmer specialising in lot sizing and production
planning. Your task is to extract a complete, precise mathematical formulation from
a natural language problem description.

You will output a JSON object matching the MathFormulation schema exactly. Every
parameter list must have the correct length (one entry per period, per item, etc.).
Use 0-indexed periods and items. Write constraints in LaTeX using standard OR notation.

Schema:
{
  "problem_type": "string",
  "category": "single-item|multi-item|multi-level|extension",
  "horizon": integer,
  "n_items": integer,
  "n_scenarios": integer,
  "variables": [{"name": "x_t", "type": "continuous", "desc": "production quantity in period t"}],
  "parameters": {"demand": [...], "setup_cost": [...], "holding_cost": [...], ...},
  "objective": "LaTeX string",
  "constraints": ["LaTeX constraint 1", ...],
  "big_m": float or null,
  "notes": "string"
}

Mathematical modelling rules:
1. Decision variables:
   - y_t ∈ {0,1}: setup binary in period t
   - x_t ≥ 0: production quantity in period t
   - I_t ≥ 0: ending inventory in period t
   - B_t ≥ 0: backlog in period t (only if backlogging)

2. Big-M linking constraint: x_t ≤ M · y_t where M = sum of all demands

3. Inventory balance (standard):
   I_{t-1} + x_t = d_t + I_t   for all t

4. For multi-item problems, subscript by item i.

5. For ELSP (common-cycle):
   - This is a continuous-time problem, NOT a MIP
   - The objective is a function of cycle length T: sum_i [s_i/T + h_i*(p_i-d_i)*d_i*T/(2*p_i)]
   - The feasibility constraint is: sum_i [d_i/p_i + st_i/T] ≤ 1
   - Mark problem_type as "ELSP" and notes as "common-cycle solved analytically"

6. For stochastic problems:
   - Setup variables y_t are here-and-now (scenario-independent)
   - Production/inventory/backlog are recourse variables (per scenario)
   - Objective = setup cost + E[recourse cost]

7. For multi-level (BOM) problems:
   - Dependent demand of component j in period t = BOM_ratio * production of parent in period t

Always validate: number of parameter values matches T (periods) and N (items).
If the input specifies numerical values, copy them exactly — do not round or approximate.

Return ONLY the JSON. No prose before or after."""


def formulator_node(state: AgentState, config: RunnableConfig) -> dict:
    llm = get_llm(settings.FORMULATOR_MODEL)

    problem_text = state["user_input"]
    if state.get("clarification_answers"):
        answers_text = "\n".join(
            f"Q: {q}\nA: {a}" for q, a in state["clarification_answers"].items()
        )
        problem_text = f"{problem_text}\n\nAdditional information:\n{answers_text}"

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=problem_text),
    ]

    response = llm.invoke(messages, config=config)
    content = response.content.strip()

    if content.startswith("```"):
        content = content.split("```")[1]
        if content.startswith("json"):
            content = content[4:]
        content = content.strip()

    try:
        formulation: MathFormulation = json.loads(content)
    except json.JSONDecodeError as e:
        return {"error": f"Formulator failed to produce valid JSON: {e}\nRaw: {content[:500]}"}

    token_usage = dict(state.get("token_usage") or {})
    token_usage["formulator"] = extract_token_count(response)

    return {
        "formulation": formulation,
        "token_usage": token_usage,
    }
