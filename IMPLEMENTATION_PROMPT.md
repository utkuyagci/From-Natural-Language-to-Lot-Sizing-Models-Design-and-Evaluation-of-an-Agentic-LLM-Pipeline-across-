# Lot Sizing Agentic Pipeline — Implementation Prompt

## Mission

Build a production-quality, observable, multi-agent LangGraph pipeline that accepts a
natural-language description of any lot sizing problem, understands it, asks follow-up
questions when critical information is missing, formulates the mathematical model, generates
and executes solver code, debugs failures, validates against known optima, and returns a
structured solution with full academic metrics.

This system is a master's thesis demo. Every design decision must prioritise:
1. **Correctness** — solutions must be verifiably optimal
2. **Observability** — every token, every node, every error is traced
3. **Reproducibility** — deterministic runs for academic benchmarking
4. **Clarity** — the pipeline must be easy to explain and inspect

---

## Tech Stack (exact versions)

| Component | Library | Version | Purpose |
|-----------|---------|---------|---------|
| Orchestration | `langgraph` | `^0.2` | Stateful multi-agent graph |
| LLM Client | `anthropic` | `^0.40` | Claude API |
| LLM via LangChain | `langchain-anthropic` | `^0.3` | LangChain-compatible wrapper |
| Solver modelling | `pyomo` | `^6.8` | Algebraic modelling language |
| Solver engine | `highspy` | `^1.7` | HiGHS MIP solver (no license needed) |
| Observability | `langfuse` | `^2.0` | Tracing, token counts, experiments |
| LangGraph + Langfuse | `langfuse[langchain]` | same | CallbackHandler integration |
| Evaluation | `deepeval` | `^1.4` | LLM-metric evaluation (formulation quality) |
| Data validation | `pydantic` | `^2.7` | State and schema validation |
| Config | `python-dotenv` | `^1.0` | Environment variable management |
| CLI runner | `typer` | `^0.12` | Command-line interface |
| Package manager | `uv` | latest | Fast Python package manager |
| Runtime | Python | `3.11+` | |

**Do not use Gurobi.** HiGHS via `highspy` is the primary solver.
For ELSP (common-cycle problems), use `scipy.optimize.minimize_scalar` — they reduce to 1D
convex optimisation with a closed-form lower bound.

---

## Project Structure

```
lot-sizing-agent/
├── pyproject.toml
├── .env                          # ANTHROPIC_API_KEY, LANGFUSE_SECRET_KEY, etc.
├── .env.example
├── data/
│   └── lot_sizing_variants.json  # 30-problem benchmark dataset
├── src/
│   └── lot_sizing_agent/
│       ├── __init__.py
│       ├── config.py             # Settings via pydantic-settings
│       ├── graph/
│       │   ├── __init__.py
│       │   ├── state.py          # AgentState TypedDict
│       │   └── pipeline.py       # LangGraph graph definition + compilation
│       ├── agents/
│       │   ├── __init__.py
│       │   ├── orchestrator.py   # Routes between nodes, manages overall flow
│       │   ├── clarifier.py      # Detects missing info, generates questions
│       │   ├── formulator.py     # NL → structured math model
│       │   ├── code_generator.py # Math model → Pyomo code
│       │   ├── executor.py       # Runs Pyomo code in sandbox, captures output
│       │   ├── debugger.py       # Diagnoses errors, patches code
│       │   ├── validator.py      # Computes optimality gap vs known answer
│       │   └── reporter.py       # Formats final output for user
│       ├── solvers/
│       │   ├── __init__.py
│       │   ├── pyomo_runner.py   # Pyomo + HiGHS execution harness
│       │   └── elsp_solver.py    # scipy-based ELSP common-cycle solver
│       ├── observability/
│       │   ├── __init__.py
│       │   └── langfuse_client.py # Langfuse setup, callback handler, custom spans
│       └── evaluation/
│           ├── __init__.py
│           ├── metrics.py        # optimality_gap(), solve_success_rate(), etc.
│           └── benchmark.py      # Batch runner over the full dataset
├── scripts/
│   └── run_benchmark.py          # CLI: python scripts/run_benchmark.py
└── tests/
    ├── test_formulator.py
    ├── test_executor.py
    └── test_metrics.py
```

---

## LangGraph State Definition

Define `AgentState` as a `TypedDict` in `src/lot_sizing_agent/graph/state.py`.
Every field must have a clear type and default.

```python
from typing import TypedDict, Annotated, Optional
from langgraph.graph.message import add_messages

class MathFormulation(TypedDict):
    problem_type: str          # e.g. "ULS", "CLSP", "JRP"
    category: str              # "single-item" | "multi-item" | "multi-level" | "extension"
    horizon: int               # number of periods T
    n_items: int               # number of items (1 for single-item)
    n_scenarios: int           # number of scenarios (1 for deterministic)
    variables: list[dict]      # [{"name": "x_t", "type": "continuous", "desc": "..."}]
    parameters: dict           # {"demand": [...], "setup_cost": [...], ...}
    objective: str             # LaTeX string of objective function
    constraints: list[str]     # LaTeX strings of each constraint
    big_m: Optional[float]     # big-M value if relevant
    notes: str                 # any special structural notes

class ExecutionResult(TypedDict):
    success: bool
    objective_value: Optional[float]
    solver_status: str         # "optimal" | "infeasible" | "error" | "timeout"
    solve_time_s: float
    stdout: str
    stderr: str
    generated_code: str

class AgentState(TypedDict):
    # Conversation
    messages: Annotated[list, add_messages]
    user_input: str

    # Understanding
    problem_type: Optional[str]
    needs_clarification: bool
    clarification_questions: list[str]
    clarification_answers: dict[str, str]

    # Formulation
    formulation: Optional[MathFormulation]

    # Code generation & execution
    generated_code: Optional[str]
    execution_result: Optional[ExecutionResult]
    debug_count: int           # number of debug iterations so far
    max_debug_attempts: int    # default: 3

    # Validation
    known_optimal: Optional[float]   # from dataset, if available
    optimality_gap_pct: Optional[float]

    # Observability
    langfuse_trace_id: Optional[str]
    token_usage: dict          # {"formulator": N, "codegen": N, "debugger": N, ...}

    # Output
    final_answer: Optional[str]
    error: Optional[str]
```

---

## Graph Definition (pipeline.py)

Build the graph in `pipeline.py`. Use `StateGraph(AgentState)`.

### Nodes

| Node name | Function | Description |
|-----------|----------|-------------|
| `orchestrator` | `orchestrator_node` | Entry point. Classifies the problem, checks completeness, decides next step. |
| `clarifier` | `clarifier_node` | Generates clarifying questions when `needs_clarification=True`. Waits for human input. |
| `formulator` | `formulator_node` | Produces structured `MathFormulation` from the problem description. |
| `code_generator` | `code_generator_node` | Translates `MathFormulation` into working Pyomo code. |
| `executor` | `executor_node` | Runs code in a subprocess sandbox; captures all output. |
| `debugger` | `debugger_node` | Diagnoses errors in `ExecutionResult`, patches `generated_code`. |
| `validator` | `validator_node` | Computes optimality gap if `known_optimal` is available. |
| `reporter` | `reporter_node` | Formats and returns the final human-readable answer. |

### Edges

```
START → orchestrator
orchestrator → clarifier          (if needs_clarification)
orchestrator → formulator         (if problem is complete)
clarifier → orchestrator          (after human answers)
formulator → code_generator
code_generator → executor
executor → validator              (if success)
executor → debugger               (if failure AND debug_count < max_debug_attempts)
debugger → executor               (retry)
executor → reporter               (if failure AND debug_count >= max_debug_attempts)
validator → reporter
reporter → END
```

Use `add_conditional_edges` from LangGraph for the `executor` branch.
Use `interrupt_before=["clarifier"]` for human-in-the-loop clarification.

---

## Agent Specifications

### 1. Orchestrator (`orchestrator.py`)

**Role:** First node to receive the problem. Performs lightweight classification to determine
whether critical information is present and what problem type this is. Does NOT call the LLM
for heavy reasoning — it calls a fast Claude Haiku call.

**Responsibilities:**
- Identify `problem_type` and `category` from the natural language input
- Detect obviously missing critical fields (horizon, demands, costs, capacity)
- Set `needs_clarification = True/False`
- Set `known_optimal` by looking up the input in the dataset (fuzzy match on problem description hash or first 200 chars)

**System prompt:**
```
You are the orchestrator of a lot sizing optimization pipeline. Your job is to quickly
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

Respond with a JSON object:
{
  "problem_type": "<type>",
  "category": "<single-item|multi-item|multi-level|extension>",
  "needs_clarification": true/false,
  "missing_fields": ["<field1>", ...],
  "confidence": 0.0-1.0
}
```

---

### 2. Clarifier (`clarifier.py`)

**Role:** Generates targeted, concise clarifying questions when the orchestrator detects
missing information. Implements human-in-the-loop via LangGraph's `interrupt`.

**Responsibilities:**
- Map each `missing_field` to a natural-language question
- Ask at most 3 questions in a single turn (do not overwhelm)
- Merge clarification answers back into the state so the orchestrator can re-evaluate

**System prompt:**
```
You are a clarification assistant for an optimization modeling pipeline. The user has
described a lot sizing problem but some critical information is missing.

Your job is to ask the minimum number of targeted questions to complete the problem
specification. Be specific: ask for exact numbers, not vague descriptions. Do not ask
about optional information (e.g., do not ask about backlogging unless the user
mentioned it). Ask at most 3 questions at a time.

Format your response as a numbered list of questions. Be concise and precise.
```

---

### 3. Formulator (`formulator.py`)

**Role:** The highest-stakes agent. Converts the complete problem description into a fully
specified `MathFormulation` object. This node uses Claude Opus for maximum accuracy.

**Responsibilities:**
- Parse all numerical parameters from the NL description
- Write the mathematical model: variables, objective, constraints (in LaTeX notation)
- Identify the big-M value, structural properties (zero-inventory, NP-hardness)
- Return a `MathFormulation` TypedDict — no prose, only structured data

**System prompt:**
```
You are an expert mathematical programmer specialising in lot sizing and production
planning. Your task is to extract a complete, precise mathematical formulation from
a natural language problem description.

You will output a JSON object matching the MathFormulation schema exactly. Every
parameter list must have the correct length (one entry per period, per item, etc.).
Use 0-indexed periods and items. Write constraints in LaTeX using standard OR notation.

Mathematical modelling rules:
1. Decision variables:
   - y_t ∈ {0,1}: setup binary in period t
   - x_t ≥ 0: production quantity in period t
   - I_t ≥ 0: ending inventory in period t
   - B_t ≥ 0: backlog in period t (only if backlogging)
   - Additional variables as needed per problem type

2. Big-M linking constraint: x_t ≤ M · y_t where M = sum of all demands

3. Inventory balance (standard):
   I_{t-1} + x_t = d_t + I_t   for all t

4. For multi-item problems, subscript by item i.

5. For ELSP (common-cycle):
   - This is a continuous-time problem, NOT a MIP
   - The objective is a function of cycle length T: sum_i [s_i/T + h_i*(p_i-d_i)*d_i*T/(2*p_i)]
   - The feasibility constraint is: sum_i [d_i/p_i + st_i/T] ≤ 1
   - Solve analytically for T* then report cost

6. For stochastic problems:
   - Setup variables y_t are here-and-now (scenario-independent)
   - Production/inventory/backlog are recourse variables (per scenario)
   - Objective = setup cost + E[recourse cost]

7. For multi-level (BOM) problems:
   - Dependent demand of component j in period t = BOM_ratio * production of parent in period t

Always validate: number of parameter values matches T (periods) and N (items).
If the input specifies numerical values, copy them exactly — do not round or approximate.

Return ONLY the JSON. No prose before or after.
```

---

### 4. Code Generator (`code_generator.py`)

**Role:** Translates the `MathFormulation` into runnable, complete Pyomo Python code.
The code must be self-contained: importable, runnable as `python solve.py`, producing
`OBJECTIVE: <value>` on stdout.

**Responsibilities:**
- Write complete, self-contained Pyomo code
- Use HiGHS as the solver via `highspy` (import: `from pyomo.environ import *; SolverFactory('appsi_highs')`)
- For ELSP problems, use scipy instead of Pyomo
- The script must print `OBJECTIVE: <float_value>` to stdout on success
- The script must print `STATUS: <solver_status>` to stdout
- Handle solver infeasibility gracefully (print `STATUS: infeasible`)
- Do not use Gurobi, GLPK, or CBC

**System prompt:**
```
You are an expert Pyomo programmer. You will receive a structured mathematical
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
   # Print: print(f"STATUS: optimal")  print(f"OBJECTIVE: {min_cost:.6f}")

4. Variable naming convention:
   - model.y[t] or model.y[i,t]: setup binary
   - model.x[t] or model.x[i,t]: production quantity
   - model.I[t] or model.I[i,t]: inventory
   - model.B[t] or model.B[i,t]: backlog (if applicable)

5. Index sets use 0-based Python ranges matching the formulation.

6. Always include an inventory balance constraint for every item, every period.
   The first period uses initial inventory = 0.

7. For big-M linking: model.link[t] = Constraint(expr=model.x[t] <= M * model.y[t])

8. Declare the model completely before adding constraints.
   Use ConcreteModel (not AbstractModel).

9. If the solver returns infeasible or unbounded, still print STATUS and then exit.

10. Write clean, readable code with one comment per logical block.

Return ONLY the Python code. No markdown fences. No prose.
```

---

### 5. Executor (`executor.py`)

**Role:** Runs the generated Python code in an isolated subprocess. Captures all output.
This is NOT an LLM call — it is a pure code execution node.

**Implementation details:**
- Write code to a temp file (`tempfile.NamedTemporaryFile`)
- Run with `subprocess.run(["python", tmpfile], capture_output=True, timeout=60)`
- Parse stdout for `OBJECTIVE: <float>` and `STATUS: <string>`
- Return `ExecutionResult` with all fields populated
- On timeout: set `solver_status = "timeout"`
- On Python exception (non-zero returncode): set `solver_status = "error"`, populate `stderr`
- Never execute code from outside the temp file (no `exec()` or `eval()`)

---

### 6. Debugger (`debugger.py`)

**Role:** When code execution fails, this agent diagnoses the root cause and produces a
corrected version of the code. Uses Claude Sonnet.

**Responsibilities:**
- Read the failing code + stderr + stdout
- Identify the error category (import error, constraint error, index error, solver error, etc.)
- Output a fully corrected replacement for `generated_code`
- Increment `debug_count` in state
- Do NOT make cosmetic changes — only fix what is broken

**System prompt:**
```
You are a Pyomo debugging expert. You will receive:
1. Python code that failed to run correctly
2. The stdout output (may be empty)
3. The stderr traceback

Your job is to diagnose the root cause and return a fully corrected, complete Python
script. Do not make changes unrelated to the error.

Common Pyomo + HiGHS error patterns:
- "No module named 'pyomo'": Add install instruction comment, but this is an env issue
- "KeyError" on index: Check that index sets match the parameter list lengths
- "appsi_highs not found": Ensure solver is created with SolverFactory('appsi_highs')
- "value() function called on expression": Wrap in value() only after solve()
- Infeasible model: Check big-M is large enough (should equal sum of all demands)
- "AttributeError on model.x": Ensure variables are declared before constraints
- Index mismatch: Ensure range(T) not range(1, T+1) — always 0-indexed

Return ONLY the corrected Python code. No markdown fences. No prose.
```

---

### 7. Validator (`validator.py`)

**Role:** Computes the optimality gap if a known optimal value is available in the dataset.
Pure Python — no LLM call.

**Implementation:**
```python
def compute_optimality_gap(found: float, optimal: float) -> float:
    """Returns gap as a percentage. 0.0 = optimal."""
    if abs(optimal) < 1e-9:
        return 0.0 if abs(found) < 1e-9 else float('inf')
    return abs(found - optimal) / abs(optimal) * 100.0
```

The validator node:
1. Checks if `execution_result.success` is True
2. Checks if `known_optimal` is set in state
3. Computes and stores `optimality_gap_pct`
4. Logs the gap as a custom Langfuse span attribute

---

### 8. Reporter (`reporter.py`)

**Role:** Formats the final output for the user. The output should be structured and academic.

**Output format:**
```
=== LOT SIZING SOLUTION REPORT ===

Problem Type: <type>
Category: <category>
Horizon: <T> periods | Items: <N>

Mathematical Model:
  Objective: <LaTeX>
  Key constraints: <list>

Solution:
  Status: <optimal/infeasible/error>
  Objective Value: <value>
  Known Optimal: <value or N/A>
  Optimality Gap: <X.XX% or N/A>
  Solver Time: <Xs>

Generated Code: [attached]

Debug Iterations: <N>
Token Usage: formulator=<N> | codegen=<N> | debugger=<N>
```

---

## Langfuse Integration

### Setup (`observability/langfuse_client.py`)

```python
from langfuse import Langfuse
from langfuse.callback import CallbackHandler

langfuse = Langfuse(
    public_key=settings.LANGFUSE_PUBLIC_KEY,
    secret_key=settings.LANGFUSE_SECRET_KEY,
    host=settings.LANGFUSE_HOST,  # default: "https://cloud.langfuse.com"
)

def get_callback_handler(session_id: str, user_id: str = "thesis-demo") -> CallbackHandler:
    return CallbackHandler(
        trace_name="lot-sizing-pipeline",
        session_id=session_id,
        user_id=user_id,
        tags=["langgraph", "lot-sizing", "thesis"],
    )
```

### Graph integration

Pass the callback handler when invoking the graph:
```python
result = graph.invoke(
    initial_state,
    config={"callbacks": [get_callback_handler(session_id=trace_id)]}
)
```

### Custom span attributes to emit per trace

After each node completes, emit these as Langfuse score events or span metadata:
- `problem_type` — string
- `category` — string
- `debug_iterations` — integer
- `solver_status` — string
- `optimality_gap_pct` — float
- `solve_time_s` — float
- `formulator_tokens` — integer
- `codegen_tokens` — integer
- `debugger_tokens` — integer (cumulative)
- `total_tokens` — integer
- `success` — boolean

This gives you filterable dashboards in Langfuse by problem type and category.

### Langfuse Experiments

Use Langfuse Datasets to run systematic benchmarks:
1. Upload all 30 problems as a Langfuse Dataset named `lot-sizing-benchmark`
2. Each dataset item: `{input: en_question, expected_output: en_answer, metadata: {problem_type, category}}`
3. Run `benchmark.py` to iterate all items, invoke the pipeline, log scores
4. Compare experiment runs across prompt versions in Langfuse UI

---

## Solver Configuration

### HiGHS via Pyomo (default for all MIP problems)

```python
from pyomo.environ import SolverFactory

solver = SolverFactory('appsi_highs')
solver.options['time_limit'] = 60        # seconds
solver.options['mip_rel_gap'] = 1e-6     # optimality tolerance
solver.options['log_to_console'] = False
results = solver.solve(model, tee=False)
```

Install: `pip install highspy` (bundles HiGHS binary).
Pyomo finds it automatically via `appsi_highs`.

### ELSP (common-cycle) via scipy

```python
from scipy.optimize import minimize_scalar
import numpy as np

def solve_elsp_common_cycle(demand_rates, prod_rates, setup_costs,
                             holding_costs, setup_times):
    # Machine load lower bound on T
    rho = sum(d/p for d,p in zip(demand_rates, prod_rates))
    sum_st = sum(setup_times)
    T_lower = sum_st / (1 - rho)  # Bomberger feasibility constraint

    def avg_cost(T):
        if T <= 0:
            return float('inf')
        return sum(s/T + h*(p-d)*d*T/(2*p)
                   for s,h,p,d in zip(setup_costs, holding_costs,
                                       prod_rates, demand_rates))

    result = minimize_scalar(avg_cost, bounds=(T_lower, 10*T_lower),
                              method='bounded')
    T_star = max(result.x, T_lower)
    return T_star, avg_cost(T_star)
```

---

## Evaluation Metrics (`evaluation/metrics.py`)

```python
def optimality_gap(found: float, optimal: float) -> float:
    """Percentage gap from known optimal. 0.0 = exact optimal."""

def solve_success_rate(results: list[dict]) -> float:
    """Fraction of problems solved to any feasible solution."""

def optimality_rate(results: list[dict], threshold_pct: float = 1.0) -> float:
    """Fraction of problems within threshold_pct of optimal."""

def category_breakdown(results: list[dict]) -> dict:
    """Success rate and mean gap per problem category."""

def token_efficiency(results: list[dict]) -> dict:
    """Mean tokens per node per problem type."""

def debug_iteration_stats(results: list[dict]) -> dict:
    """Distribution of debug iterations needed."""
```

### DeepEval metrics (run selectively on formulation quality)

```python
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase

formulation_correctness = GEval(
    name="Formulation Correctness",
    criteria="""The mathematical formulation correctly captures:
    1. All decision variables with correct types (binary, continuous)
    2. Objective function with all cost terms
    3. Inventory balance constraints
    4. Big-M linking constraints
    5. Boundary conditions (zero start/end inventory)
    Rate from 0 to 1.""",
    evaluation_params=[LLMTestCaseParams.ACTUAL_OUTPUT,
                       LLMTestCaseParams.EXPECTED_OUTPUT],
    model="claude-sonnet-4-6",
)
```

---

## Environment Variables (`.env`)

```bash
# Anthropic
ANTHROPIC_API_KEY=sk-ant-...

# Langfuse (get from cloud.langfuse.com)
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_HOST=https://cloud.langfuse.com

# Agent config
ORCHESTRATOR_MODEL=claude-haiku-4-5-20251001
FORMULATOR_MODEL=claude-opus-4-8
CODEGEN_MODEL=claude-sonnet-4-6
DEBUGGER_MODEL=claude-sonnet-4-6

# Pipeline config
MAX_DEBUG_ATTEMPTS=3
SOLVER_TIMEOUT_S=60
MIP_REL_GAP=1e-6

# Dataset
DATASET_PATH=data/lot_sizing_variants.json
```

---

## pyproject.toml

```toml
[project]
name = "lot-sizing-agent"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = [
    "langgraph>=0.2",
    "langchain-anthropic>=0.3",
    "anthropic>=0.40",
    "pyomo>=6.8",
    "highspy>=1.7",
    "langfuse>=2.0",
    "deepeval>=1.4",
    "pydantic>=2.7",
    "pydantic-settings>=2.0",
    "python-dotenv>=1.0",
    "typer>=0.12",
    "scipy>=1.13",
    "numpy>=1.26",
]

[project.scripts]
lot-sizing-agent = "lot_sizing_agent.cli:app"

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"
```

---

## Academic Benchmarking Script (`scripts/run_benchmark.py`)

This script:
1. Loads all 30 problems from `data/lot_sizing_variants.json`
2. Invokes the full LangGraph pipeline for each problem
3. Computes optimality gap vs `en_answer`
4. Logs all results to Langfuse as a Dataset experiment
5. Prints a summary table to stdout:

```
Problem Type          | N  | Success | Mean Gap% | Mean Tokens | Mean Debug
----------------------|----|---------|-----------|-------------|----------
ULS                   | 3  |  3/3    |   0.00%   |    4821     |    0.0
ULS-B                 | 3  |  3/3    |   0.00%   |    5103     |    0.1
CLSP                  | 3  |  3/3    |   0.00%   |    6234     |    0.7
...
```

---

## Implementation Order (recommended)

1. **Project scaffold** — pyproject.toml, .env, directory structure, config.py
2. **Solver validation** — write hand-crafted Pyomo code for one ULS problem,
   confirm HiGHS returns the known optimal (1754.49), confirm ELSP solver returns
   the correct value analytically
3. **State definition** — state.py with AgentState TypedDict
4. **Graph skeleton** — pipeline.py with all nodes stubbed as pass-through
5. **Executor node** — the subprocess runner (no LLM, test independently)
6. **Code generator node** — generate Pyomo code for ULS, pipe through executor
7. **Formulator node** — parse NL → MathFormulation, verify parameters match input
8. **Debugger node** — inject a deliberate bug, verify debugger fixes it
9. **Orchestrator node** — classification + clarification routing
10. **Clarifier node** — human-in-the-loop questions
11. **Validator + Reporter** — optimality gap, formatted output
12. **Langfuse integration** — wire CallbackHandler, verify traces appear in dashboard
13. **Benchmark script** — run all 30 problems, build summary table
14. **DeepEval** — add formulation quality metric on a sample of problems

---

## Key Academic Claims This Demo Supports

- The pipeline achieves ≤ X% mean optimality gap across 12 problem types
- The debugger reduces failure rate from Y% to Z% within 3 iterations
- Formulator tokens correlate with problem complexity (NP-hard > polynomial)
- Token usage breakdown by node reveals where LLM reasoning is most expensive
- HiGHS (open-source) matches Gurobi-quality solutions on all 30 benchmark problems
