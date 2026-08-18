from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from ..config import settings, get_llm, extract_token_count
from ..graph.state import AgentState

SYSTEM_PROMPT = """You are a Pyomo debugging expert. You will receive:
1. Python code that failed to run correctly
2. The stdout output (may be empty)
3. The stderr traceback

Your job is to diagnose the root cause and return a fully corrected, complete Python
script. Do not make changes unrelated to the error.

Common Pyomo + HiGHS error patterns:
- "No module named 'pyomo'": environment issue — note it but still fix the logic
- "KeyError" on index: Check that index sets match the parameter list lengths
- "appsi_highs not found": Ensure solver is created with SolverFactory('appsi_highs')
- "value() function called on expression": Wrap in value() only after solve()
- Infeasible model: Check big-M is large enough (should equal sum of all demands)
- "AttributeError on model.x": Ensure variables are declared before constraints
- Index mismatch: Ensure range(T) not range(1, T+1) — always 0-indexed
- termination_condition attribute missing: Use str(results.solver.termination_condition)

Return ONLY the corrected Python code. No markdown fences. No prose."""


def debugger_node(state: AgentState, config: RunnableConfig) -> dict:
    llm = get_llm(settings.DEBUGGER_MODEL)

    execution_result = state.get("execution_result", {})
    code = state.get("generated_code", "")
    stdout = execution_result.get("stdout", "") if execution_result else ""
    stderr = execution_result.get("stderr", "") if execution_result else ""

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"FAILING CODE:\n```python\n{code}\n```\n\n"
                f"STDOUT:\n{stdout or '(empty)'}\n\n"
                f"STDERR:\n{stderr or '(empty)'}"
            )
        ),
    ]

    response = llm.invoke(messages, config=config)
    fixed_code = response.content.strip()

    if fixed_code.startswith("```"):
        lines = fixed_code.split("\n")
        fixed_code = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])

    token_usage = dict(state.get("token_usage") or {})
    token_usage["debugger"] = token_usage.get("debugger", 0) + extract_token_count(response)

    return {
        "generated_code": fixed_code,
        "debug_count": state.get("debug_count", 0) + 1,
        "token_usage": token_usage,
    }
