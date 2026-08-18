"""Tests for evaluation metrics."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from lot_sizing_agent.evaluation.metrics import (
    optimality_gap,
    solve_success_rate,
    optimality_rate,
    debug_iteration_stats,
    category_breakdown,
)


def test_optimality_gap_exact():
    assert optimality_gap(100.0, 100.0) == 0.0


def test_optimality_gap_nonzero():
    gap = optimality_gap(105.0, 100.0)
    assert abs(gap - 5.0) < 1e-9


def test_optimality_gap_zero_optimal():
    assert optimality_gap(0.0, 0.0) == 0.0
    assert optimality_gap(1.0, 0.0) == float("inf")


def test_solve_success_rate():
    results = [{"success": True}, {"success": False}, {"success": True}]
    assert abs(solve_success_rate(results) - 2 / 3) < 1e-9


def test_optimality_rate():
    results = [
        {"optimality_gap_pct": 0.0},
        {"optimality_gap_pct": 0.5},
        {"optimality_gap_pct": 2.0},
    ]
    assert abs(optimality_rate(results, 1.0) - 2 / 3) < 1e-9


def test_debug_iteration_stats():
    results = [{"debug_count": 0}, {"debug_count": 1}, {"debug_count": 0}]
    stats = debug_iteration_stats(results)
    assert stats["max"] == 1
    assert abs(stats["zero_debug_rate"] - 2 / 3) < 1e-9


def test_category_breakdown():
    results = [
        {"category": "single-item", "success": True, "optimality_gap_pct": 0.0},
        {"category": "single-item", "success": False, "optimality_gap_pct": None},
        {"category": "multi-item", "success": True, "optimality_gap_pct": 1.0},
    ]
    bd = category_breakdown(results)
    assert bd["single-item"]["n"] == 2
    assert bd["single-item"]["success_rate"] == 0.5
    assert bd["multi-item"]["n"] == 1
