#!/usr/bin/env python3
"""
Post-process the 5-run benchmark results.
Run this after multi_run_benchmark.py completes.

Output:
  results/multi_run_5x/full_analysis.json   — per-problem + per-run + aggregate
  results/multi_run_5x/full_analysis.txt    — human-readable summary table

Usage:
    PYTHONPATH=src python scripts/analyze_multi_run.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

RUN_DIR = Path("results/multi_run_5x")
N_RUNS = 5


def std(vals: list[float]) -> float:
    n = len(vals)
    if n < 2:
        return 0.0
    mu = sum(vals) / n
    return math.sqrt(sum((v - mu) ** 2 for v in vals) / (n - 1))


# ── Load all run JSONs ─────────────────────────────────────────────────────────
runs: list[dict] = []
for i in range(1, N_RUNS + 1):
    path = RUN_DIR / f"run_{i:02d}.json"
    if not path.exists():
        print(f"WARNING: {path} not found — skipping run {i}")
        continue
    with open(path) as f:
        runs.append(json.load(f))

if not runs:
    print("No run files found. Is the benchmark done?")
    raise SystemExit(1)

n_runs_found = len(runs)
print(f"Loaded {n_runs_found} run(s) from {RUN_DIR}/")

solvers = runs[0]["results"].keys()
n_problems = runs[0]["n_problems"]

# ── Per-problem stats across runs ─────────────────────────────────────────────
per_problem: list[dict] = []

for prob_idx in range(n_problems):
    # Load from run_01 for static fields
    first_run_prob = runs[0]["results"]
    ref = runs[0]["results"]["agent"][prob_idx]

    problem_entry: dict = {
        "problem_index": prob_idx + 1,
        "problem_type":  ref.get("problem_type"),
        "category":      ref.get("category"),
        "known_optimal": ref.get("known_optimal"),
        "solvers": {},
    }

    for solver in solvers:
        prob_runs = [run["results"][solver][prob_idx] for run in runs]

        successes    = [r["success"] for r in prob_runs]
        times        = [r["total_time_s"] for r in prob_runs]
        costs        = [r["estimated_cost_usd"] for r in prob_runs]
        llm_calls    = [r["n_llm_calls"] for r in prob_runs]
        debug_counts = [r.get("debug_count") or 0 for r in prob_runs]
        gaps         = [r["optimality_gap_pct"] for r in prob_runs if r["optimality_gap_pct"] is not None]
        objs         = [r["objective_value"] for r in prob_runs if r["objective_value"] is not None]

        problem_entry["solvers"][solver] = {
            # Per-run raw scores
            "per_run": [
                {
                    "run": i + 1,
                    "success":           prob_runs[i]["success"],
                    "objective_value":   prob_runs[i]["objective_value"],
                    "optimality_gap_pct": prob_runs[i]["optimality_gap_pct"],
                    "total_time_s":      prob_runs[i]["total_time_s"],
                    "tokens":            prob_runs[i]["input_tokens"] + prob_runs[i]["output_tokens"],
                    "estimated_cost_usd": prob_runs[i]["estimated_cost_usd"],
                    "n_llm_calls":       prob_runs[i]["n_llm_calls"],
                    "debug_count":       prob_runs[i].get("debug_count"),
                }
                for i in range(len(prob_runs))
            ],
            # Aggregate across runs
            "pass_rate":          round(sum(successes) / len(successes), 4),
            "passes":             sum(successes),
            "mean_time_s":        round(sum(times) / len(times), 2),
            "std_time_s":         round(std(times), 2),
            "mean_cost_usd":      round(sum(costs) / len(costs), 6),
            "mean_llm_calls":     round(sum(llm_calls) / len(llm_calls), 2),
            "mean_debug_count":   round(sum(debug_counts) / len(debug_counts), 2),
            "mean_gap_pct":       round(sum(gaps) / len(gaps), 4) if gaps else None,
            "std_gap_pct":        round(std(gaps), 4) if len(gaps) > 1 else None,
            "mean_objective":     round(sum(objs) / len(objs), 4) if objs else None,
            "std_objective":      round(std(objs), 4) if len(objs) > 1 else None,
        }

    per_problem.append(problem_entry)


# ── Per-run stats ─────────────────────────────────────────────────────────────
per_run: list[dict] = []

for run_idx, run in enumerate(runs):
    run_entry: dict = {"run": run_idx + 1, "solvers": {}}
    for solver in solvers:
        rd = run["results"][solver]
        passes = sum(1 for r in rd if r["success"])
        times  = [r["total_time_s"] for r in rd]
        costs  = [r["estimated_cost_usd"] for r in rd]
        calls  = [r["n_llm_calls"] for r in rd]
        debugs = [r.get("debug_count") or 0 for r in rd]
        gaps   = [r["optimality_gap_pct"] for r in rd if r["optimality_gap_pct"] is not None]

        run_entry["solvers"][solver] = {
            "pass_rate_pct":      round(passes / n_problems * 100, 1),
            "passes":             passes,
            "mean_time_s":        round(sum(times) / len(times), 2),
            "mean_cost_usd":      round(sum(costs) / len(costs), 6),
            "total_cost_usd":     round(sum(costs), 5),
            "mean_llm_calls":     round(sum(calls) / len(calls), 2),
            "mean_debug_count":   round(sum(debugs) / len(debugs), 2),
            "mean_gap_pct":       round(sum(gaps) / len(gaps), 4) if gaps else None,
        }
    per_run.append(run_entry)


# ── Overall aggregate ─────────────────────────────────────────────────────────
overall: dict = {"n_runs": n_runs_found, "n_problems": n_problems, "solvers": {}}

for solver in solvers:
    run_pass_rates = [e["solvers"][solver]["pass_rate_pct"] for e in per_run]
    run_times      = [e["solvers"][solver]["mean_time_s"]   for e in per_run]
    run_costs      = [e["solvers"][solver]["mean_cost_usd"] for e in per_run]
    run_calls      = [e["solvers"][solver]["mean_llm_calls"] for e in per_run]
    run_debugs     = [e["solvers"][solver]["mean_debug_count"] for e in per_run]
    run_gaps       = [e["solvers"][solver]["mean_gap_pct"] for e in per_run if e["solvers"][solver]["mean_gap_pct"] is not None]

    overall["solvers"][solver] = {
        "mean_pass_rate_pct":  round(sum(run_pass_rates) / n_runs_found, 2),
        "std_pass_rate_pct":   round(std(run_pass_rates), 2),
        "mean_time_s":         round(sum(run_times) / n_runs_found, 2),
        "std_time_s":          round(std(run_times), 2),
        "mean_cost_usd":       round(sum(run_costs) / n_runs_found, 6),
        "mean_llm_calls":      round(sum(run_calls) / n_runs_found, 2),
        "mean_debug_count":    round(sum(run_debugs) / n_runs_found, 2),
        "mean_gap_pct":        round(sum(run_gaps) / len(run_gaps), 4) if run_gaps else None,
    }


# ── Save JSON ──────────────────────────────────────────────────────────────────
analysis = {
    "overall":     overall,
    "per_run":     per_run,
    "per_problem": per_problem,
}
json_path = RUN_DIR / "full_analysis.json"
with open(json_path, "w") as f:
    json.dump(analysis, f, indent=2)
print(f"Saved: {json_path}")


# ── Human-readable summary ────────────────────────────────────────────────────
lines: list[str] = []
lines.append("=" * 80)
lines.append(f"MULTI-RUN BENCHMARK ANALYSIS  ({n_runs_found} runs × {n_problems} problems)")
lines.append("=" * 80)

lines.append("\n── OVERALL AGGREGATE ──────────────────────────────────────────────────────────")
col = 22
lines.append("  " + " " * 30 + "agent".rjust(col) + "llm".rjust(col))
lines.append("  " + "-" * (30 + col * 2))
rows = [
    ("Pass Rate (%)",        lambda s: f"{s['mean_pass_rate_pct']:.1f} ± {s['std_pass_rate_pct']:.1f}"),
    ("Mean Time / problem",  lambda s: f"{s['mean_time_s']:.1f}s ± {s['std_time_s']:.1f}s"),
    ("Mean Cost / problem",  lambda s: f"${s['mean_cost_usd']:.5f}"),
    ("Mean Opt. Gap (%)",    lambda s: f"{s['mean_gap_pct']:.4f}" if s['mean_gap_pct'] is not None else "N/A"),
    ("Mean LLM Calls",       lambda s: f"{s['mean_llm_calls']:.2f}"),
    ("Mean Debug Iters",     lambda s: f"{s['mean_debug_count']:.2f}"),
]
for label, fmt in rows:
    vals = [fmt(overall["solvers"][sv]) for sv in ["agent", "llm"]]
    lines.append(f"  {label:<30}" + "".join(v.rjust(col) for v in vals))

lines.append("\n── PER-RUN SCORES ─────────────────────────────────────────────────────────────")
for sv in ["agent", "llm"]:
    lines.append(f"\n  {sv.upper()}")
    lines.append(f"  {'Run':<6} {'Pass%':>7} {'Time(s)':>10} {'Cost($)':>10} {'LLM calls':>10} {'Debug':>7} {'Gap%':>8}")
    lines.append("  " + "-" * 60)
    for re in per_run:
        s = re["solvers"][sv]
        gap = f"{s['mean_gap_pct']:.4f}" if s["mean_gap_pct"] is not None else "N/A"
        lines.append(
            f"  {re['run']:<6} {s['pass_rate_pct']:>7.1f} {s['mean_time_s']:>10.1f} "
            f"{s['mean_cost_usd']:>10.5f} {s['mean_llm_calls']:>10.2f} "
            f"{s['mean_debug_count']:>7.2f} {gap:>8}"
        )

lines.append("\n── PER-PROBLEM AGGREGATE (across all runs) ────────────────────────────────────")
lines.append(f"\n  {'#':<4} {'Problem Type':<46} {'Agent pass':>10} {'LLM pass':>10} {'Ag gap%':>8} {'LLM gap%':>9}")
lines.append("  " + "-" * 92)
for pp in per_problem:
    ag = pp["solvers"]["agent"]
    ll = pp["solvers"]["llm"]
    ag_gap  = f"{ag['mean_gap_pct']:.2f}" if ag["mean_gap_pct"] is not None else "N/A"
    llm_gap = f"{ll['mean_gap_pct']:.2f}" if ll["mean_gap_pct"] is not None else "N/A"
    lines.append(
        f"  {pp['problem_index']:<4} {pp['problem_type'][:45]:<46} "
        f"{ag['passes']}/{n_runs_found}  ({ag['pass_rate']*100:4.0f}%) "
        f"{ll['passes']}/{n_runs_found}  ({ll['pass_rate']*100:4.0f}%) "
        f"{ag_gap:>8} {llm_gap:>9}"
    )

txt_path = RUN_DIR / "full_analysis.txt"
with open(txt_path, "w") as f:
    f.write("\n".join(lines))
print(f"Saved: {txt_path}")
print("\n".join(lines))
