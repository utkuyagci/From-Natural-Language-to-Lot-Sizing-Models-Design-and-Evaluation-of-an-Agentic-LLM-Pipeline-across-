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
from .metrics import (
    summary_table,
    comparison_table,
    category_breakdown,
    extension_breakdown,
)
from .solvers import AgentSolver, LLMSolver, BenchmarkResult

# ── Dataset helpers ────────────────────────────────────────────────────────────

def load_dataset(path: Optional[str] = None) -> list[dict]:
    dataset_path = Path(path or settings.DATASET_PATH)
    with open(dataset_path) as f:
        return json.load(f)


def _load_problems(
    problems: str,
    dataset_path: Optional[str],
    categories: Optional[list[str]] = None,
    tiers: Optional[list[int]] = None,
) -> list[dict]:
    """
    Load problems based on filter:
      'synthetic' → lot_sizing_benchmark.json (ordered by complexity tier)
      'real'      → real_lot_sizing_problems.json
      'all'       → synthetic + real concatenated

    categories/tiers optionally narrow the run to part of the complexity axis;
    the dataset order is preserved either way.
    """
    if problems == "real":
        dataset = load_dataset(dataset_path or settings.REAL_DATASET_PATH)
    elif problems == "all":
        synthetic = load_dataset(dataset_path or settings.DATASET_PATH)
        real = load_dataset(settings.REAL_DATASET_PATH)
        dataset = synthetic + real
    else:
        dataset = load_dataset(dataset_path or settings.DATASET_PATH)

    if categories:
        wanted = set(categories)
        dataset = [d for d in dataset if d.get("category") in wanted]
    if tiers:
        wanted_tiers = set(tiers)
        dataset = [d for d in dataset if d.get("complexity_tier") in wanted_tiers]
    return dataset


# ── Run output helpers ───────────────────────────────────────────────────────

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
        # Ad-hoc runs land under results/scratch/; experiments/ is written by
        # scripts/run_experiment.py, which owns the <config>/rep-NN layout.
        results_dir = Path("results") / "scratch"
        results_dir.mkdir(parents=True, exist_ok=True)
        full_path = results_dir / f"{problems}_run_{ts}.json"

    run_dir = full_path.parent / full_path.stem
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir, full_path


# ── Agent-only benchmark ───────────────────────────────────────────────────────

def _run_one(graph, item: dict) -> dict:
    """Run the pipeline on a single dataset item (prose or raw instance)."""
    question = item["en_question"]
    known_optimal = item.get("en_answer")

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
    )

    try:
        final_state = graph.invoke(initial_state, config=run_config)
    except Exception as e:
        final_state = {**initial_state, "error": str(e)}

    log_solution_scores(final_state)

    execution_result = final_state.get("execution_result") or {}
    return {
        "instance_id": item.get("instance_id", "unknown"),
        "problem_type": item.get("problem_type", "unknown"),
        "category": item.get("category", "unknown"),
        "complexity_tier": item.get("complexity_tier", 0),
        "extensions": item.get("extensions", []),
        "known_optimal": known_optimal,
        "success": execution_result.get("success", False),
        "objective_value": execution_result.get("objective_value"),
        "solver_status": execution_result.get("solver_status", "error"),
        "solve_time_s": execution_result.get("solve_time_s", 0.0),
        "optimality_gap_pct": final_state.get("optimality_gap_pct"),
        "debug_count": final_state.get("debug_count", 0),
        "token_usage": final_state.get("token_usage", {}),
        "error": final_state.get("error"),
    }


def run_benchmark(
    limit: Optional[int] = None,
    dataset_path: Optional[str] = None,
    problems: str = "synthetic",
    verbose: bool = True,
    categories: Optional[list[str]] = None,
    tiers: Optional[list[int]] = None,
    output_path: Optional[str] = None,
    save: bool = True,
) -> list[dict]:
    dataset = _load_problems(problems, dataset_path, categories, tiers)
    if limit:
        dataset = dataset[:limit]

    run_dir = full_json_path = None
    if save:
        run_dir, full_json_path = _make_run_dir(output_path, problems)

    graph = build_graph()
    results: list[dict] = []

    if is_enabled():
        from langfuse import observe
        runner = observe(name="lot-sizing-benchmark-item", as_type="agent")(_run_one)
    else:
        runner = _run_one

    for i, item in enumerate(dataset):
        if verbose:
            print(f"\n[{i+1}/{len(dataset)}] tier {item.get('complexity_tier', '?')} "
                  f"| {item.get('category', '?')} | {item.get('instance_id', '?')} "
                  f"— known_optimal={item.get('en_answer')}")

        result = runner(graph, item)
        results.append(result)

        # Save per-problem immediately, same layout as run_comparison, so an
        # interrupted run keeps everything finished up to that point.
        if save and run_dir is not None:
            _save_problem_result(run_dir, i + 1, item, {"agent": result})

        if verbose:
            status = "OK" if result["success"] else "FAIL"
            gap = f"{result['optimality_gap_pct']:.4f}%" if result["optimality_gap_pct"] is not None else "N/A"
            print(f"  {status} | obj={result['objective_value']} | gap={gap} | debug={result['debug_count']}")

    if verbose:
        print("\n" + "=" * 80)
        print(summary_table(results))

    if save and run_dir is not None and full_json_path is not None:
        payload = {
            "run_timestamp": datetime.now().isoformat(),
            "dataset": problems,
            "n_problems": len(dataset),
            "models": {
                "orchestrator": settings.ORCHESTRATOR_MODEL,
                "formulator": settings.FORMULATOR_MODEL,
                "codegen": settings.CODEGEN_MODEL,
                "debugger": settings.DEBUGGER_MODEL,
            },
            "pass_rate": f"{sum(1 for r in results if r['success'])}/{len(results)}",
            "by_category": category_breakdown(results),
            "by_extension": extension_breakdown(results),
            "results": results,
        }
        with open(full_json_path, "w") as f:
            json.dump(payload, f, indent=2)
        with open(run_dir / "summary.json", "w") as f:
            json.dump({k: v for k, v in payload.items() if k != "results"}, f, indent=2)

        if verbose:
            print(f"\nFull results JSON   : {full_json_path}")
            print(f"Summary JSON        : {run_dir}/summary.json")

    return results


def _save_problem_result(
    run_dir: Path,
    index: int,
    item: dict,
    results_by_solver: dict[str, BenchmarkResult],
) -> None:
    """Save one problem's results (all solvers) as a single JSON file."""
    slug = re.sub(r"[^\w]", "_", item.get("instance_id") or item.get("problem_type", "unknown"))[:40]
    filename = run_dir / f"problem_{index:03d}_{slug}.json"
    payload = {
        "problem_index": index,
        "instance_id": item.get("instance_id"),
        "problem_type": item.get("problem_type"),
        "category": item.get("category"),
        "complexity_tier": item.get("complexity_tier"),
        "extensions": item.get("extensions", []),
        "known_optimal": item.get("en_answer"),
        "question_preview": item.get("en_question", "")[:300],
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
    categories: Optional[list[str]] = None,
    tiers: Optional[list[int]] = None,
) -> dict[str, list[BenchmarkResult]]:
    """
    Run AgentSolver and LLMSolver on the same dataset and print a
    side-by-side comparison.

    Args:
        problems: 'synthetic' | 'real' | 'all'
        output_path: path for the full JSON results file (auto-generated if None)
        categories: restrict to these categories (complexity axis)
        tiers: restrict to these complexity tiers
    """
    dataset = _load_problems(problems, dataset_path, categories, tiers)
    if limit:
        dataset = dataset[:limit]

    run_dir, full_json_path = _make_run_dir(output_path, problems)

    solvers = [AgentSolver(), LLMSolver()]
    all_results: dict[str, list[BenchmarkResult]] = {s.name: [] for s in solvers}

    n = len(dataset)
    for i, item in enumerate(dataset):
        question_preview = item.get("en_question", "")[:250].replace("\n", " ")
        source = item.get("source", "")

        if verbose:
            print(f"\n{'─'*70}", flush=True)
            print(f"[{i+1}/{n}] {item.get('problem_type', '?')}", flush=True)
            print(f"  Instance : {item.get('instance_id', '?')}", flush=True)
            print(f"  Category : {item.get('category', '?')} "
                  f"(tier {item.get('complexity_tier', '?')})", flush=True)
            extensions = item.get("extensions") or []
            if extensions:
                print(f"  Features : {', '.join(extensions)}", flush=True)
            if source:
                print(f"  Source   : {source[:80]}", flush=True)
            print(f"  Optimal  : {item.get('en_answer')}", flush=True)
            print(f"  Question : {question_preview}...", flush=True)
            print(flush=True)

        problem_results: dict[str, BenchmarkResult] = {}

        for solver in solvers:
            result = solver.solve(item)
            all_results[solver.name].append(result)
            problem_results[solver.name] = result

            if verbose:
                status = "OK " if result["success"] else "FAIL"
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
        "by_category": {
            name: category_breakdown(list(results))
            for name, results in all_results.items()
        },
        "by_extension": {
            name: extension_breakdown(list(results))
            for name, results in all_results.items()
        },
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
