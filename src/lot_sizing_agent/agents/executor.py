import re
import subprocess
import sys
import tempfile
import time
from langchain_core.runnables import RunnableConfig

from ..config import settings
from ..graph.state import AgentState, ExecutionResult


def executor_node(state: AgentState, config: RunnableConfig) -> dict:
    code = state.get("generated_code", "")
    if not code:
        result: ExecutionResult = {
            "success": False,
            "objective_value": None,
            "solver_status": "error",
            "solve_time_s": 0.0,
            "stdout": "",
            "stderr": "No generated code to execute",
            "generated_code": "",
        }
        return {"execution_result": result}

    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write(code)
        tmp_path = f.name

    start = time.time()
    try:
        proc = subprocess.run(
            [sys.executable, tmp_path],
            capture_output=True,
            text=True,
            timeout=settings.SOLVER_TIMEOUT_S,
        )
        elapsed = time.time() - start
        stdout = proc.stdout
        stderr = proc.stderr
        timed_out = False
    except subprocess.TimeoutExpired:
        elapsed = time.time() - start
        stdout = ""
        stderr = f"Execution timed out after {settings.SOLVER_TIMEOUT_S}s"
        timed_out = True
        proc = None

    # Parse STATUS and OBJECTIVE from stdout
    status_match = re.search(r"STATUS:\s*(\S+)", stdout)
    obj_match = re.search(r"OBJECTIVE:\s*([\d.e+\-]+)", stdout)

    solver_status = status_match.group(1).lower() if status_match else ("timeout" if timed_out else "error")
    objective_value = float(obj_match.group(1)) if obj_match else None

    success = (
        solver_status in ("optimal", "ok", "feasible")
        and objective_value is not None
        and (proc is not None and proc.returncode == 0)
    )

    result: ExecutionResult = {
        "success": success,
        "objective_value": objective_value,
        "solver_status": solver_status,
        "solve_time_s": round(elapsed, 3),
        "stdout": stdout,
        "stderr": stderr if proc is None or proc.returncode != 0 else "",
        "generated_code": code,
    }

    return {"execution_result": result}
