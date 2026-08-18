"""
Batch runner over the lot sizing benchmark datasets.
Each problem run is traced individually in Langfuse via @observe.
"""
from __future__ import annotations

import json
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

from ..config import settings
from ..graph.pipeline import build_graph, make_initial_state
from ..observability.langfuse_client import (
    get_langfuse_handler,
    log_solution_scores,
    is_enabled,
)
from .metrics import summary_table, comparison_table
from .solvers import AgentSolver, LLMSolver, BenchmarkResult

# ── Dataset helpers ────────────────────────────────────────────────────────────

def load_dataset(path: Optional[str] = None) -> list[dict]:
    dataset_path = Path(path or settings.DATASET_PATH)
    with open(dataset_path) as f:
        return json.load(f)


def _load_problems(problems: str, dataset_path: Optional[str]) -> list[dict]:
    """
    Load problems based on filter:
      'synthetic' → lot_sizing_variants.json
      'real'      → real_lot_sizing_problems.json
      'clsp'      → CLSPL manifest (raw .PRN instances, no prose)
      'all'       → synthetic + real concatenated
    """
    if problems == "real":
        return load_dataset(dataset_path or settings.REAL_DATASET_PATH)
    if problems == "clsp":
        return load_dataset(dataset_path or settings.CLSP_MANIFEST_PATH)
    if problems == "all":
        synthetic = load_dataset(dataset_path or settings.DATASET_PATH)
        real = load_dataset(settings.REAL_DATASET_PATH)
        return synthetic + real
    # default: synthetic
    return load_dataset(dataset_path or settings.DATASET_PATH)


def resolve_instance_payload(item: dict) -> Optional[dict]:
    """
    Manifest items carry a pointer to a raw instance directory rather than a
    problem statement. Load the actual arrays here, at run time, so the
    benchmark file stays an index and the source data is never rewritten.
    """
    if not item.get("instance_path"):
        return None
    from ..adapters.clsp_loader import load_clspl_instance
    return load_clspl_instance(item["instance_id"], item["source"])


def describe_item(item: dict) -> str:
    """Human-readable one-liner for logging, for prose and manifest items alike."""
    if item.get("instance_path"):
        return (
            f"{item['id']} ({item['n_items']} items x {item['n_periods']} periods, "
            f"{item['n_machines']} machine)"
        )
    return item.get("en_question", "")[:250].replace("\n", " ")


# ── Agent-only benchmark ───────────────────────────────────────────────────────

def _run_one(graph, item: dict) -> dict:
    """Run the pipeline on a single dataset item (prose or raw instance)."""
    question = item.get("en_question") or describe_item(item)
    known_optimal = item.get("en_answer")
    problem_type = item.get("problem_type", "unknown")

    callbacks = []
    handler = get_langfuse_handler()
    if handler:
        callbacks.append(handler)

    run_config: dict = {"configurable": {"thread_id": str(uuid.uuid4())}}
    if callbacks:
        run_config["callbacks"] = callbacks

    initial_state = make_initial_state(
        user_input=question,
        known_optimal=known_optimal,
        formulation=item.get("formulation"),
        instance_payload=resolve_instance_payload(item),
        lower_bound=item.get("lower_bound"),
    )

    try:
        final_state = graph.invoke(initial_state, config=run_config)
    except Exception as e:
        final_state = {**initial_state, "error": str(e)}

    log_solution_scores(final_state)

    execution_result = final_state.get("execution_result") or {}
    return {
        "id": item.get("id"),
        "problem_type": problem_type,
        "category": item.get("category", "unknown"),
        "known_optimal": known_optimal,
        "lower_bound": item.get("lower_bound"),
        "success": execution_result.get("success", False),
        "objective_value": execution_result.get("objective_value"),
        "solver_status": execution_result.get("solver_status", "error"),
        "solve_time_s": execution_result.get("solve_time_s", 0.0),
        "optimality_gap_pct": final_state.get("optimality_gap_pct"),
        "formulation_sound": final_state.get("formulation_sound"),
        "soundness_violation": final_state.get("soundness_violation"),
        "debug_count": final_state.get("debug_count", 0),
        "token_usage": final_state.get("token_usage", {}),
        "error": final_state.get("error"),
    }


def run_benchmark(
    limit: Optional[int] = None,
    dataset_path: Optional[str] = None,
    problems: str = "synthetic",
    verbose: bool = True,
) -> list[dict]:
    dataset = _load_problems(problems, dataset_path)
    if limit:
        dataset = dataset[:limit]

    graph = build_graph()
    results: list[dict] = []

    if is_enabled():
        from langfuse import observe
        runner = observe(name="lot-sizing-benchmark-item", as_type="agent")(_run_one)
    else:
        runner = _run_one

    for i, item in enumerate(dataset):
        if verbose:
            label = item.get("id") or item.get("problem_type", "?")
            print(f"\n[{i+1}/{len(dataset)}] {label} "
                  f"— known_optimal={item.get('en_answer')}")

        result = runner(graph, item)
        results.append(result)

        if verbose:
            if result.get("formulation_sound") is False:
                status = "UNSOUND"
            elif result["success"]:
                status = "OK"
            else:
                status = "FAIL"
            gap = f"{result['optimality_gap_pct']:.4f}%" if result["optimality_gap_pct"] is not None else "N/A"
            print(f"  {status} | obj={result['objective_value']} | gap={gap} | debug={result['debug_count']}")
            if result.get("soundness_violation"):
                print(f"    ! {result['soundness_violation']}")

    if verbose:
        print("\n" + "=" * 80)
        print(summary_table(results))

    return results


# ── Comparison benchmark ───────────────────────────────────────────────────────

def _make_run_dir(output_path: Optional[str], problems: str) -> tuple[Path, Path]:
    """
    Returns (run_dir, full_json_path).
    If output_path is given, derives run_dir from it.
    Otherwise auto-generates a timestamped path under results/.
    """
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    if output_path:
        full_path = Path(output_path)
    else:
        results_dir = Path("results")
        results_dir.mkdir(exist_ok=True)
        full_path = results_dir / f"{problems}_run_{ts}.json"

    run_dir = full_path.parent / full_path.stem
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir, full_path


def _save_problem_result(
    run_dir: Path,
    index: int,
    item: dict,
    results_by_solver: dict[str, BenchmarkResult],
) -> None:
    """Save one problem's results (all solvers) as a single JSON file."""
    slug = re.sub(r"[^\w]", "_", item.get("problem_type", "unknown"))[:40]
    filename = run_dir / f"problem_{index:03d}_{slug}.json"
    payload = {
        "problem_index": index,
        "id": item.get("id"),
        "problem_type": item.get("problem_type"),
        "category": item.get("category"),
        "known_optimal": item.get("en_answer"),
        "lower_bound": item.get("lower_bound"),
        "instance_path": item.get("instance_path"),
        "question_preview": describe_item(item)[:300],
        "results": {
            solver: dict(result)
            for solver, result in results_by_solver.items()
        },
    }
    with open(filename, "w") as f:
        json.dump(payload, f, indent=2)


def run_comparison(
    limit: Optional[int] = None,
    dataset_path: Optional[str] = None,
    problems: str = "synthetic",
    output_path: Optional[str] = None,
    verbose: bool = True,
) -> dict[str, list[BenchmarkResult]]:
    """
    Run AgentSolver and LLMSolver on the same dataset and print a
    side-by-side comparison.

    Args:
        problems: 'synthetic' | 'real' | 'all'
        output_path: path for the full JSON results file (auto-generated if None)
    """
    dataset = _load_problems(problems, dataset_path)
    if limit:
        dataset = dataset[:limit]

    run_dir, full_json_path = _make_run_dir(output_path, problems)

    solvers = [AgentSolver(), LLMSolver()]
    all_results: dict[str, list[BenchmarkResult]] = {s.name: [] for s in solvers}

    n = len(dataset)
    for i, item in enumerate(dataset):
        question_preview = describe_item(item)
        source = item.get("citation") or item.get("source", "")

        if verbose:
            print(f"\n{'─'*70}", flush=True)
            print(f"[{i+1}/{n}] {item.get('problem_type', '?')}", flush=True)
            print(f"  Category : {item.get('category', '?')}", flush=True)
            if source:
                print(f"  Source   : {source[:80]}", flush=True)
            print(f"  Optimal  : {item.get('en_answer')}", flush=True)
            if item.get("lower_bound") is not None:
                print(f"  Lower bd : {item['lower_bound']}", flush=True)
            print(f"  Question : {question_preview}...", flush=True)
            print(flush=True)

        problem_results: dict[str, BenchmarkResult] = {}

        for solver in solvers:
            result = solver.solve(item)
            all_results[solver.name].append(result)
            problem_results[solver.name] = result

            if verbose:
                if result.get("formulation_sound") is False:
                    status = "UNSOUND"
                elif result["success"]:
                    status = "OK "
                else:
                    status = "FAIL"
                gap = (
                    f"{result['optimality_gap_pct']:.4f}%"
                    if result["optimality_gap_pct"] is not None
                    else "N/A"
                )
                debug_str = f"debug={result['debug_count']}" if result.get("debug_count") is not None else "debug=—"
                print(
                    f"  [{solver.name:8s}] {status} | "
                    f"obj={result['objective_value']} | gap={gap} | "
                    f"t={result['total_time_s']:.1f}s | "
                    f"tok={result['input_tokens']+result['output_tokens']} | "
                    f"cost=${result['estimated_cost_usd']:.5f} | "
                    f"{debug_str}",
                    flush=True,
                )

        # Save this problem's result immediately
        _save_problem_result(run_dir, i + 1, item, problem_results)

    if verbose:
        print(f"\n{'='*80}")
        print(comparison_table(all_results))

    # Save full results JSON
    serialisable = {
        "run_timestamp": datetime.now().isoformat(),
        "dataset": problems,
        "n_problems": len(dataset),
        "solvers": list(all_results.keys()),
        "results": {
            name: [dict(r) for r in results]
            for name, results in all_results.items()
        },
    }
    with open(full_json_path, "w") as f:
        json.dump(serialisable, f, indent=2)

    # Save summary JSON in run dir
    summary_path = run_dir / "summary.json"
    summary_payload = {
        "run_timestamp": serialisable["run_timestamp"],
        "dataset": problems,
        "n_problems": len(dataset),
        "agent": {
            "pass_rate": f"{sum(1 for r in all_results['agent'] if r['success'])}/{len(dataset)}",
            "total_cost_usd": round(sum(r["estimated_cost_usd"] for r in all_results["agent"]), 5),
            "total_time_s": round(sum(r["total_time_s"] for r in all_results["agent"]), 1),
        },
        "llm": {
            "pass_rate": f"{sum(1 for r in all_results['llm'] if r['success'])}/{len(dataset)}",
            "total_cost_usd": round(sum(r["estimated_cost_usd"] for r in all_results["llm"]), 5),
            "total_time_s": round(sum(r["total_time_s"] for r in all_results["llm"]), 1),
        },
    }
    with open(summary_path, "w") as f:
        json.dump(summary_payload, f, indent=2)

    if verbose:
        print(f"\nPer-problem results : {run_dir}/")
        print(f"Full results JSON   : {full_json_path}")

    return all_results
