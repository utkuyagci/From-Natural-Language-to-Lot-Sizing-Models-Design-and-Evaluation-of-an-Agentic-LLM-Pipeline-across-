"""
The instance_interpreter agent.

Handles benchmark instances that arrive as raw structured data files rather
than prose. It replaces the orchestrator+formulator stages for that input:
those two exist to recover structure from natural language, and there is no
natural language here.

What this agent does NOT do is restate the numbers. The loader
(adapters/clsp_loader.py) has already read them exactly, and this node merges
those arrays into the formulation verbatim after the model returns. The agent's
output is the *model*: which problem type this is, the decision variables, the
objective, and the constraint set. That division keeps the interesting
reasoning with the agent while making numeric corruption structurally
impossible.
"""
import json

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from ..config import settings, get_llm, extract_token_count
from ..graph.state import AgentState, MathFormulation

SYSTEM_PROMPT = """You are an expert in lot sizing model formulation. You receive a benchmark
instance from the Sürie (2002) CLSPL test library, already parsed into typed numeric arrays,
and must produce the mathematical formulation it encodes.

## The library and its file format

Each instance is a directory of 11 fixed-format ASCII files:

| File | Content | Structure |
|---|---|---|
| INDEX.PRN | Index data | 1 row: J, T, M |
| P-BEDARF.PRN | Demand series | J rows (products) x T columns (periods) |
| KAPAZ.PRN | Capacities | M rows x T columns (per period) |
| LAGKOST.PRN | Holding cost coefficient | 1 row, J columns |
| RUESTK.PRN | Setup cost coefficient | J rows, 1 column |
| RUESTZ.PRN | Setup time profiles | each row: m, j, st_jm |
| PRODKOEF.PRN | Production coefficients | each row: m, j, a_mj |
| UEBER-KS.PRN | Overtime cost coefficients | M rows, 1 column |
| L0.PRN | Beginning inventories | 1 row, J columns |
| LT.PRN | Ending inventories | 1 row, J columns |
| DIREKT-B.PRN | Demand (BOM) coefficients | each row: j, k, r_jk — EMPTY for single-level |

These have already been read for you into canonical keys (see the user message).
You do not need to parse anything, and you must not restate any numeric values.

## The model: CLSPL (Capacitated Lot-Sizing Problem with Linked Lot-Sizes)

Minimise inventory holding + setup + overtime cost. There is NO direct unit
production cost — a lot-size carries no per-unit charge, only the setup that
enables it and the inventory it creates.

The defining feature is the LINKED LOT-SIZE (setup carryover): if a product is
set up in period t-1 and its setup is preserved unbroken into period t, then
NEITHER setup cost NOR setup time is charged again in period t. Model this with
a link variable w[j,t] alongside the usual setup binary y[j,t].


## Output

Return ONLY a JSON object, no markdown fences, no prose:

{
  "problem_type": "CLSPL (Capacitated Lot Sizing with Linked Lot-Sizes)",
  "category": "multi-item",
  "horizon": <int>,
  "n_items": <int>,
  "n_scenarios": 1,
  "variables": [{"name": "...", "type": "continuous|binary", "desc": "..."}],
  "objective": "<LaTeX>",
  "constraints": ["<LaTeX>", ...],
  "big_m": null,
  "notes": "<modelling notes for the code generator>"
}

Refer to parameters by their canonical names (demand, holding_cost, setup_cost,
setup_time, capacity_per_period, overtime_cost, capacity_consumption_per_unit,
initial_inventory, final_inventory). Do NOT inline numeric values anywhere in
your output — the arrays are attached automatically and any number you write
would be redundant at best and wrong at worst.

Use 0-indexed items and periods. Set big_m to null; a per-item big-M equal to
that item's total demand is derived downstream."""


def instance_interpreter_node(state: AgentState, config: RunnableConfig) -> dict:
    payload = state.get("instance_payload")
    if not payload:
        return {"error": "instance_interpreter invoked without an instance_payload"}

    params = payload.get("parameters") or {}

    # The model sees the SHAPE of the data and a small sample for orientation,
    # never the full arrays: it has no reason to read 600 demand values to decide
    # what the model is, and showing them only invites it to echo them back.
    summary = {
        "instance": payload.get("instance"),
        "source": payload.get("source"),
        "files_present": payload.get("files_present"),
        "n_items": params.get("n_items"),
        "n_periods": params.get("n_periods"),
        "n_machines": params.get("n_machines"),
        "is_single_level": not params.get("bom_edges"),
        "available_parameter_keys": sorted(params.keys()),
        "parameter_shapes": {
            k: (f"{len(v)}x{len(v[0])}" if isinstance(v, list) and v and isinstance(v[0], list)
                else (f"{len(v)}" if isinstance(v, list) else "scalar"))
            for k, v in params.items()
        },
    }

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(
            content=(
                "Produce the CLSPL formulation for this instance. The numeric arrays are "
                "already loaded under the canonical keys listed below and will be attached "
                "to your formulation automatically — reference them by name only.\n\n"
                f"{json.dumps(summary, indent=2)}"
            )
        ),
    ]

    llm = get_llm(settings.FORMULATOR_MODEL)
    response = llm.invoke(messages, config=config)
    content = response.content.strip()

    if content.startswith("```"):
        content = content.split("```")[1]
        if content.startswith("json"):
            content = content[4:]
        content = content.strip()

    try:
        model_part = json.loads(content)
    except json.JSONDecodeError as e:
        return {"error": f"instance_interpreter produced invalid JSON: {e}\nRaw: {content[:500]}"}

    # The agent supplies the model; the loader supplies the numbers. Parameters
    # are attached here rather than taken from the response, so a hallucinated
    # or truncated array cannot reach the solver.
    formulation: MathFormulation = {
        "problem_type": model_part.get("problem_type", "CLSPL"),
        "category": model_part.get("category", "multi-item"),
        "horizon": params.get("n_periods"),
        "n_items": params.get("n_items"),
        "n_scenarios": 1,
        "variables": model_part.get("variables", []),
        "parameters": params,
        "objective": model_part.get("objective", ""),
        "constraints": model_part.get("constraints", []),
        "big_m": model_part.get("big_m"),
        "notes": model_part.get("notes", ""),
    }

    token_usage = dict(state.get("token_usage") or {})
    token_usage["instance_interpreter"] = extract_token_count(response)

    return {
        "formulation": formulation,
        "problem_type": formulation["problem_type"],
        "token_usage": token_usage,
    }
