#!/usr/bin/env python3 -u
"""
Run the agent vs. LLM comparison N times over the 36 synthetic problems
and compute aggregate statistics across runs.

Usage:
    PYTHONPATH=src python scripts/multi_run_benchmark.py
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from lot_sizing_agent.evaluation.benchmark import run_comparison

N_RUNS = 5
RUN_DIR = Path("results/multi_run_5x")
RUN_DIR.mkdir(parents=True, exist_ok=True)

LOG = RUN_DIR / "progress.log"

def log(msg: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def _std(vals: list[float]) -> float:
    import math
    n = len(vals)
    if n < 2:
        return 0.0
    mu = sum(vals) / n
    return math.sqrt(sum((v - mu) ** 2 for v in vals) / (n - 1))


all_run_results: list[dict] = []

for run_idx in range(1, N_RUNS + 1):
    log(f"{'='*60}")
    log(f"STARTING RUN {run_idx}/{N_RUNS}")
    log(f"{'='*60}")

    output_path = str(RUN_DIR / f"run_{run_idx:02d}.json")

    results = run_comparison(
        problems="synthetic",
        output_path=output_path,
        verbose=True,
    )
    all_run_results.append({name: [dict(r) for r in res] for name, res in results.items()})
    log(f"RUN {run_idx} COMPLETE")


# ── Aggregate stats ────────────────────────────────────────────────────────────
log("\nComputing aggregate stats...")

solvers = ["agent", "llm"]
agg: dict = {"n_runs": N_RUNS, "n_problems_per_run": 36, "stats": {}, "per_run": {}}

for solver in solvers:
    per_run_pass  = []
    per_run_time  = []
    per_run_gap   = []
    per_run_cost  = []
    per_run_calls = []
    per_run_debug = []

    for run in all_run_results:
        rd = run[solver]
        n  = len(rd)
        passes = sum(1 for r in rd if r["success"])
        per_run_pass.append(passes / n * 100)
        per_run_time.append(sum(r["total_time_s"] for r in rd) / n)
        gaps = [r["optimality_gap_pct"] for r in rd if r.get("optimality_gap_pct") is not None]
        per_run_gap.append(sum(gaps) / len(gaps) if gaps else None)
        per_run_cost.append(sum(r["estimated_cost_usd"] for r in rd) / n)
        per_run_calls.append(sum(r["n_llm_calls"] for r in rd) / n)
        debugs = [r.get("debug_count", 0) or 0 for r in rd]
        per_run_debug.append(sum(debugs) / n)

    gaps_clean = [g for g in per_run_gap if g is not None]

    agg["stats"][solver] = {
        "mean_pass_rate_pct":      round(sum(per_run_pass)  / N_RUNS, 2),
        "std_pass_rate_pct":       round(_std(per_run_pass), 2),
        "mean_time_s":             round(sum(per_run_time)  / N_RUNS, 2),
        "std_time_s":              round(_std(per_run_time), 2),
        "mean_optimality_gap_pct": round(sum(gaps_clean) / len(gaps_clean), 4) if gaps_clean else None,
        "mean_cost_usd":           round(sum(per_run_cost)  / N_RUNS, 6),
        "mean_llm_calls":          round(sum(per_run_calls) / N_RUNS, 2),
        "mean_debug_count":        round(sum(per_run_debug) / N_RUNS, 2),
    }
    agg["per_run"][solver] = {
        "pass_rate_pct": per_run_pass,
        "mean_time_s":   per_run_time,
        "mean_gap_pct":  per_run_gap,
        "mean_cost_usd": per_run_cost,
        "mean_llm_calls":per_run_calls,
    }


# Recompute std now that per_run arrays are fully populated
for solver in solvers:
    per_run_pass  = agg["per_run"][solver]["pass_rate_pct"]
    per_run_time  = agg["per_run"][solver]["mean_time_s"]
    agg["stats"][solver]["std_pass_rate_pct"] = round(_std(per_run_pass), 2)
    agg["stats"][solver]["std_time_s"]        = round(_std(per_run_time), 2)


# ── Print summary ──────────────────────────────────────────────────────────────
log("\n" + "="*60)
log("AGGREGATE RESULTS ACROSS 5 RUNS (36 problems each)")
log("="*60)
for solver in solvers:
    s = agg["stats"][solver]
    log(f"\n{solver.upper()}:")
    log(f"  Pass rate:          {s['mean_pass_rate_pct']:.1f}% ± {s['std_pass_rate_pct']:.1f}%")
    log(f"  Mean time/problem:  {s['mean_time_s']:.1f}s ± {s['std_time_s']:.1f}s")
    if s["mean_optimality_gap_pct"] is not None:
        log(f"  Mean opt. gap:      {s['mean_optimality_gap_pct']:.4f}%")
    log(f"  Mean cost/problem:  ${s['mean_cost_usd']:.5f}")
    log(f"  Mean LLM calls:     {s['mean_llm_calls']:.2f}")
    log(f"  Mean debug iters:   {s['mean_debug_count']:.2f}")

# ── Save ───────────────────────────────────────────────────────────────────────
agg_path = RUN_DIR / "aggregate_stats.json"
with open(agg_path, "w") as f:
    json.dump(agg, f, indent=2)
log(f"\nAggregate stats saved to {agg_path}")
log("DONE.")
