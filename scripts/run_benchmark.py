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
    debug_iteration_stats,
    category_breakdown,
    extension_breakdown,
)


def main():
    parser = argparse.ArgumentParser(description="Run lot sizing benchmark")
    parser.add_argument("--limit", type=int, default=None, help="Limit to first N problems")
    parser.add_argument("--problems", type=str, default="synthetic",
                        choices=["synthetic", "real", "all"],
                        help="Which dataset to run")
    parser.add_argument("--dataset", type=str, default=None, help="Override dataset path")
    parser.add_argument("--category", action="append", default=None,
                        help="Restrict to a category (repeatable)")
    parser.add_argument("--tier", action="append", type=int, default=None,
                        help="Restrict to a complexity tier 1-6 (repeatable)")
    parser.add_argument("--output", type=str, default=None,
                        help="Results JSON path (auto-generated under results/ if omitted)")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-problem output")
    args = parser.parse_args()

    results = run_benchmark(
        limit=args.limit,
        problems=args.problems,
        dataset_path=args.dataset,
        verbose=not args.quiet,
        categories=args.category,
        tiers=args.tier,
        output_path=args.output,
    )

    print("\n=== Aggregate Metrics ===")
    print(f"Total problems:       {len(results)}")
    print(f"Solve success rate:   {solve_success_rate(results):.1%}")
    print(f"Optimality rate (1%): {optimality_rate(results, 1.0):.1%}")

    dbg = debug_iteration_stats(results)
    if dbg:
        print(f"Mean debug iterations: {dbg['mean']:.2f}")
        print(f"Zero-debug rate:       {dbg['zero_debug_rate']:.1%}")

    def _print_breakdown(title: str, breakdown: dict) -> None:
        print(f"\n=== {title} ===")
        for key, stats in breakdown.items():
            gap = f"{stats['mean_gap_pct']:.4f}%" if stats["mean_gap_pct"] is not None else "N/A"
            print(f"  {key:<28} n={stats['n']:<3} success={stats['success_rate']:.0%} gap={gap}")

    _print_breakdown("Category Breakdown (complexity axis)", category_breakdown(results))
    _print_breakdown("Extension Breakdown (feature axis)", extension_breakdown(results))


if __name__ == "__main__":
    main()
