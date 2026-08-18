#!/usr/bin/env python
"""
Standalone benchmark script.
Run: python scripts/run_benchmark.py [--limit N]
"""
import sys
import argparse
from pathlib import Path

# Allow running without installing the package
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from lot_sizing_agent.evaluation.benchmark import run_benchmark
from lot_sizing_agent.evaluation.metrics import (
    solve_success_rate,
    optimality_rate,
    formulation_soundness_rate,
    soundness_violations,
    debug_iteration_stats,
    category_breakdown,
)


def main():
    parser = argparse.ArgumentParser(description="Run lot sizing benchmark")
    parser.add_argument("--limit", type=int, default=None, help="Limit to first N problems")
    parser.add_argument("--problems", type=str, default="synthetic",
                        choices=["synthetic", "real", "clsp", "all"],
                        help="Which dataset to run")
    parser.add_argument("--dataset", type=str, default=None, help="Override dataset path")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-problem output")
    args = parser.parse_args()

    results = run_benchmark(
        limit=args.limit,
        problems=args.problems,
        dataset_path=args.dataset,
        verbose=not args.quiet,
    )

    print("\n=== Aggregate Metrics ===")
    print(f"Total problems:       {len(results)}")
    print(f"Solve success rate:   {solve_success_rate(results):.1%}")
    print(f"Optimality rate (1%): {optimality_rate(results, 1.0):.1%}")

    soundness = formulation_soundness_rate(results)
    if soundness is not None:
        violations = soundness_violations(results)
        print(f"Formulation soundness: {soundness:.1%} "
              f"({len(violations)} lower-bound violation(s))")
        for v in violations:
            print(f"  ! {v.get('id') or v.get('problem_type')}: {v.get('soundness_violation')}")

    dbg = debug_iteration_stats(results)
    if dbg:
        print(f"Mean debug iterations: {dbg['mean']:.2f}")
        print(f"Zero-debug rate:       {dbg['zero_debug_rate']:.1%}")

    print("\n=== Category Breakdown ===")
    for cat, stats in category_breakdown(results).items():
        gap = f"{stats['mean_gap_pct']:.4f}%" if stats["mean_gap_pct"] is not None else "N/A"
        print(f"  {cat:<20} n={stats['n']} success={stats['success_rate']:.0%} gap={gap}")


if __name__ == "__main__":
    main()
