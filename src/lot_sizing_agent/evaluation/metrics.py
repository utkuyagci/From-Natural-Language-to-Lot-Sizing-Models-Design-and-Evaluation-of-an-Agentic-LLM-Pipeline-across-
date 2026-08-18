"""
Pure-Python evaluation metrics for the lot sizing benchmark.
No external ML libraries required.
"""
from __future__ import annotations


def optimality_gap(found: float, optimal: float) -> float:
    """Percentage gap from known optimal. 0.0 = exact optimal."""
    if abs(optimal) < 1e-9:
        return 0.0 if abs(found) < 1e-9 else float("inf")
    return abs(found - optimal) / abs(optimal) * 100.0


def solve_success_rate(results: list[dict]) -> float:
    """
    Fraction of problems solved to any feasible solution.

    A run whose objective violates a published lower bound does NOT count: the
    solver succeeded but the model it solved was the wrong one, so treating it
    as a success would inflate this rate with answers that are provably invalid.
    """
    if not results:
        return 0.0
    successes = sum(
        1 for r in results
        if r.get("success", False) and r.get("formulation_sound") is not False
    )
    return successes / len(results)


def formulation_soundness_rate(results: list[dict]) -> float | None:
    """
    Of the runs that could be checked against a published lower bound, the
    fraction whose objective respects it.

    Reported separately from solve success because it measures a different
    failure: not "the pipeline could not produce an answer" but "the pipeline
    produced a confident answer to the wrong model". Returns None when no run
    had a bound to check against.
    """
    checkable = [r for r in results if r.get("formulation_sound") is not None]
    if not checkable:
        return None
    return sum(1 for r in checkable if r["formulation_sound"]) / len(checkable)


def soundness_violations(results: list[dict]) -> list[dict]:
    """The runs that failed the lower-bound check, for inspection."""
    return [r for r in results if r.get("formulation_sound") is False]


def optimality_rate(results: list[dict], threshold_pct: float = 1.0) -> float:
    """
    Fraction of problems within threshold_pct of known optimal.

    Runs that failed the lower-bound check are excluded: their gap is computed
    against a different (unsound) model, so a small gap there is not evidence of
    a good answer and would otherwise flatter this metric.
    """
    eligible = [
        r for r in results
        if r.get("optimality_gap_pct") is not None and r.get("formulation_sound") is not False
    ]
    if not eligible:
        return 0.0
    within = sum(1 for r in eligible if r["optimality_gap_pct"] <= threshold_pct)
    return within / len(eligible)


def category_breakdown(results: list[dict]) -> dict[str, dict]:
    """Success rate and mean gap per problem category."""
    by_category: dict[str, list[dict]] = {}
    for r in results:
        cat = r.get("category", "unknown")
        by_category.setdefault(cat, []).append(r)

    breakdown = {}
    for cat, items in by_category.items():
        success_count = sum(1 for r in items if r.get("success", False))
        gaps = [r["optimality_gap_pct"] for r in items if r.get("optimality_gap_pct") is not None]
        breakdown[cat] = {
            "n": len(items),
            "success_rate": success_count / len(items),
            "mean_gap_pct": sum(gaps) / len(gaps) if gaps else None,
        }
    return breakdown


def token_efficiency(results: list[dict]) -> dict[str, dict]:
    """Mean tokens per node per problem type."""
    by_type: dict[str, list[dict]] = {}
    for r in results:
        pt = r.get("problem_type", "unknown")
        by_type.setdefault(pt, []).append(r)

    efficiency = {}
    for pt, items in by_type.items():
        node_totals: dict[str, list[int]] = {}
        for r in items:
            for node, tokens in (r.get("token_usage") or {}).items():
                node_totals.setdefault(node, []).append(tokens)
        efficiency[pt] = {
            node: round(sum(vals) / len(vals))
            for node, vals in node_totals.items()
        }
    return efficiency


def debug_iteration_stats(results: list[dict]) -> dict:
    """Distribution of debug iterations needed."""
    counts = [r.get("debug_count", 0) for r in results]
    if not counts:
        return {}
    return {
        "mean": sum(counts) / len(counts),
        "max": max(counts),
        "zero_debug_rate": sum(1 for c in counts if c == 0) / len(counts),
        "distribution": {i: counts.count(i) for i in sorted(set(counts))},
    }


_COMPLEXITY_TIER: dict[str, int] = {
    "single-item": 1,   # further split by difficulty below
    "multi-item": 3,
    "multi-level": 4,
    "extension": 5,
}

_POLYNOMIAL_TYPES = {"ULS", "ULS-B", "ULS-LS"}


def _tier(result: dict) -> int:
    cat = result.get("category", "")
    if cat == "single-item":
        pt = result.get("problem_type", "")
        # Tier 1 = polynomial single-item, Tier 2 = NP-hard single-item
        return 1 if any(pt.startswith(p) for p in _POLYNOMIAL_TYPES) else 2
    return _COMPLEXITY_TIER.get(cat, 0)


def complexity_ceiling(results: list[dict], min_pass_rate: float = 0.5) -> int:
    """
    Highest complexity tier at which the solver achieves >= min_pass_rate.
    Returns 0 if nothing passes.
    """
    by_tier: dict[int, list[dict]] = {}
    for r in results:
        t = _tier(r)
        by_tier.setdefault(t, []).append(r)

    ceiling = 0
    for tier, items in sorted(by_tier.items()):
        rate = sum(1 for r in items if r.get("success")) / len(items)
        if rate >= min_pass_rate:
            ceiling = tier
    return ceiling


def comparison_table(all_results: dict[str, list[dict]]) -> str:
    """Print a side-by-side comparison of multiple solvers."""
    solvers = list(all_results.keys())
    col_w = 18

    def _fmt(val, fmt=None) -> str:
        if val is None:
            return "N/A"
        return format(val, fmt) if fmt else str(val)

    def _row(label: str, values: list[str]) -> str:
        return f"  {label:<28}" + "".join(v.rjust(col_w) for v in values)

    lines = ["", "Benchmark Comparison", "=" * (30 + col_w * len(solvers))]
    lines.append("  " + " " * 28 + "".join(s.rjust(col_w) for s in solvers))
    lines.append("  " + "-" * (28 + col_w * len(solvers)))

    # Overall metrics
    for name in solvers:
        results = all_results[name]
        n = len(results)
        passes = sum(1 for r in results if r.get("success"))
        gaps = [r["optimality_gap_pct"] for r in results if r.get("optimality_gap_pct") is not None]
        times = [r.get("total_time_s", 0) for r in results]
        tokens = [r.get("input_tokens", 0) + r.get("output_tokens", 0) for r in results]
        costs = [r.get("estimated_cost_usd", 0) for r in results]
        calls = [r.get("n_llm_calls", 0) for r in results]

    rows_data: list[tuple[str, list]] = [
        ("Pass Rate", [
            f"{sum(1 for r in all_results[n] if r.get('success'))}/{len(all_results[n])} "
            f"({100*sum(1 for r in all_results[n] if r.get('success'))/len(all_results[n]):.0f}%)"
            for n in solvers
        ]),
        ("Optimality Rate (≤1%)", [
            f"{100*optimality_rate(all_results[n]):.0f}%" for n in solvers
        ]),
        ("Formulation Soundness", [
            (f"{100*rate:.0f}%" if (rate := formulation_soundness_rate(all_results[n])) is not None
             else "—")
            for n in solvers
        ]),
        ("Lower-bound Violations", [
            str(len(soundness_violations(all_results[n]))) for n in solvers
        ]),
        ("Complexity Ceiling (tier)", [
            str(complexity_ceiling(all_results[n])) for n in solvers
        ]),
        ("Mean Total Time (s)", [
            f"{sum(r.get('total_time_s',0) for r in all_results[n])/len(all_results[n]):.1f}"
            for n in solvers
        ]),
        ("Mean Tokens", [
            f"{round(sum(r.get('input_tokens',0)+r.get('output_tokens',0) for r in all_results[n])/len(all_results[n]))}"
            for n in solvers
        ]),
        ("Mean Cost (est. USD)", [
            f"${sum(r.get('estimated_cost_usd',0) for r in all_results[n])/len(all_results[n]):.5f}"
            for n in solvers
        ]),
        ("Mean LLM Calls", [
            f"{sum(r.get('n_llm_calls',0) for r in all_results[n])/len(all_results[n]):.1f}"
            for n in solvers
        ]),
    ]

    for label, values in rows_data:
        lines.append(_row(label, values))

    # Per-category breakdown
    lines.append("")
    lines.append("  By Category:")
    all_cats = sorted({r.get("category","?") for n in solvers for r in all_results[n]})
    lines.append("  " + f"{'Category':<16}" + "".join(s.rjust(col_w) for s in solvers))
    lines.append("  " + "-" * (16 + col_w * len(solvers)))
    for cat in all_cats:
        row_vals = []
        for name in solvers:
            items = [r for r in all_results[name] if r.get("category") == cat]
            if not items:
                row_vals.append("—")
                continue
            passes = sum(1 for r in items if r.get("success"))
            row_vals.append(f"{passes}/{len(items)} ({100*passes//len(items)}%)")
        lines.append("  " + f"{cat:<16}" + "".join(v.rjust(col_w) for v in row_vals))

    return "\n".join(lines)


def summary_table(results: list[dict]) -> str:
    """Print a summary table grouped by problem type."""
    by_type: dict[str, list[dict]] = {}
    for r in results:
        pt = r.get("problem_type", "unknown")
        by_type.setdefault(pt, []).append(r)

    header = f"{'Problem Type':<25} | {'N':>3} | {'Success':>7} | {'Mean Gap%':>9} | {'Mean Tokens':>11} | {'Mean Debug':>10}"
    separator = "-" * len(header)
    rows = [header, separator]

    for pt, items in sorted(by_type.items()):
        n = len(items)
        success = sum(1 for r in items if r.get("success", False))
        gaps = [r["optimality_gap_pct"] for r in items if r.get("optimality_gap_pct") is not None]
        mean_gap = f"{sum(gaps)/len(gaps):.2f}%" if gaps else "N/A"
        tokens = [sum((r.get("token_usage") or {}).values()) for r in items]
        mean_tokens = round(sum(tokens) / len(tokens)) if tokens else 0
        debugs = [r.get("debug_count", 0) for r in items]
        mean_debug = f"{sum(debugs)/len(debugs):.1f}"

        rows.append(
            f"{pt:<25} | {n:>3} | {success:>3}/{n:<3} | {mean_gap:>9} | {mean_tokens:>11} | {mean_debug:>10}"
        )

    return "\n".join(rows)
