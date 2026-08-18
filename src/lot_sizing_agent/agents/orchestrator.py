import json
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from ..config import settings, get_llm, extract_token_count
from ..graph.state import AgentState

SYSTEM_PROMPT = """You are the orchestrator of a lot sizing optimization pipeline. Your job is to quickly
classify the problem and identify whether any critical information is missing.

Lot sizing problem types you must recognise:
- ULS: Uncapacitated Lot Sizing (Wagner-Whitin). Single item, no capacity, deterministic demand.
- ULS-B: ULS with Backlogging.
- ULS-LS: ULS with Lost Sales.
- CLSP: Capacitated Lot Sizing (single or multi-item). Has per-period production capacity.
- CLSP-ST: CLSP with Startup Costs (cold-start penalty).
- JRP: Joint Replenishment Problem. Multiple items, shared major setup cost.
- ELSP: Economic Lot Scheduling Problem. Common-cycle, continuous demand, machine feasibility.
- MLLS: Multi-Level Lot Sizing. Bill-of-materials structure, dependent demand.
- MLCLSP: Multi-Level Capacitated Lot Sizing.
- Stochastic: Two-stage stochastic lot sizing with scenarios.
- SDST: Sequence-Dependent Setup Times/Costs.
- Perishable: Fixed shelf-life constraints.
- Remanufacturing: Manufacturing + remanufacturing with returns.
- GreenLS: Carbon emission cap constraint.
- MultiEchelon: Serial supply chain multi-echelon.

Critical information that MUST be present to formulate any problem:
- Planning horizon (number of periods)
- Demand values (per period, per item)
- Cost structure (at minimum: setup cost and one of holding/production cost)

Respond with a JSON object ONLY (no markdown fences):
{
  "problem_type": "<type>",
  "category": "<single-item|multi-item|multi-level|extension>",
  "needs_clarification": true/false,
  "missing_fields": ["<field1>", ...],
  "confidence": 0.0-1.0
}"""


def orchestrator_node(state: AgentState, config: RunnableConfig) -> dict:
    llm = get_llm(settings.ORCHESTRATOR_MODEL)

    # Build problem text from user input + any prior clarification answers
    problem_text = state["user_input"]
    if state.get("clarification_answers"):
        answers_text = "\n".join(
            f"Q: {q}\nA: {a}" for q, a in state["clarification_answers"].items()
        )
        problem_text = f"{problem_text}\n\nAdditional information provided:\n{answers_text}"

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=problem_text),
    ]

    response = llm.invoke(messages, config=config)
    content = response.content.strip()

    # Strip markdown fences if model adds them
    if content.startswith("```"):
        content = content.split("```")[1]
        if content.startswith("json"):
            content = content[4:]
        content = content.strip()

    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        # Fallback: assume complete and try to proceed
        parsed = {
            "problem_type": "ULS",
            "category": "single-item",
            "needs_clarification": False,
            "missing_fields": [],
            "confidence": 0.5,
        }

    token_usage = dict(state.get("token_usage") or {})
    token_usage["orchestrator"] = extract_token_count(response)

    updates: dict = {
        "problem_type": parsed.get("problem_type", "Unknown"),
        "needs_clarification": parsed.get("needs_clarification", False),
        "token_usage": token_usage,
    }

    if parsed.get("needs_clarification"):
        updates["clarification_questions"] = parsed.get("missing_fields", [])

    return updates
