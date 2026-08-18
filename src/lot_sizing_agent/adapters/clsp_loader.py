"""
Deterministic loader for the Sürie (2002) CLSPL benchmark instances in
data/clsp_data/testdata/{data,datam}.

This module does ONE job: turn the raw .PRN files of an instance into typed
numeric arrays under canonical keys. It makes no modelling decisions — which
model applies, what the constraints are, and how these arrays map onto model
roles is the job of the instance_interpreter agent.

The split is deliberate. Reading bytes into arrays has exactly one correct
answer and no research value, but it is where silent corruption would live
(a single mistyped digit in a 600-number demand matrix invalidates the
instance and every metric computed from it). So the numbers are loaded here,
exactly, and are passed to the agent — and onward to code generation — by
reference. They never pass through an LLM's output tokens.

Canonical parameter keys produced for a CLSPL instance:
    n_items, n_periods, n_machines      ints
    demand                              J x T
    holding_cost, setup_cost,           J
      setup_time, capacity_consumption_per_unit,
      initial_inventory, final_inventory
    capacity_per_period                 T
    overtime_cost                       float
    bom_edges                           list (empty => single-level)

`datab` (multi-level MLCLSP, a different file layout and a different model
whose capacity/holding/setup parameters are derived rather than stored) is
deliberately NOT handled here yet — see load_mlclsp_instance below.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

TESTDATA_ROOT = Path(__file__).resolve().parents[3] / "data" / "clsp_data" / "testdata"

CLSPL_SOURCES = ("data", "datam")


# ── low-level file reading ──────────────────────────────────────────────────

def _read_prn(path: Path) -> list[list[str]]:
    # DOS-era files carry a trailing 0x1A (SUB/EOF) byte; strip it so a
    # genuinely-empty DIREKT-B.PRN (single-level instance) reads as empty.
    text = path.read_text().replace("\x1a", "").strip()
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append([tok.strip() for tok in line.split(",")])
    return rows


def _read_floats(path: Path) -> list[list[float]]:
    return [[float(x) for x in row] for row in _read_prn(path)]


class _Dir:
    """Case-insensitive file lookup — filename casing is inconsistent across pools."""

    def __init__(self, folder: Path):
        self._listing = {p.name.lower(): p for p in folder.iterdir()}

    def __call__(self, name: str) -> Path:
        p = self._listing.get(name.lower())
        if p is None:
            raise FileNotFoundError(f"{name} not found")
        return p

    def has(self, name: str) -> bool:
        return name.lower() in self._listing

    def names(self) -> list[str]:
        return sorted(p.name for p in self._listing.values())


# ── published solutions ─────────────────────────────────────────────────────

def load_solution_maps() -> dict[str, dict[int, tuple[float, float]]]:
    """{source: {instance_id: (best_known, lower_bound)}} for data/datam/datab."""
    out: dict[str, dict[int, tuple[float, float]]] = {}

    for source, filename, best_col, lb_col in (
        ("data", "sol.xls", 1, 2),
        ("datam", "solm.xls", 1, 2),
        ("datab", "solb.xls", 8, 9),
    ):
        sheet = pd.ExcelFile(TESTDATA_ROOT / filename).parse("Tabelle1", header=None)
        out[source] = {
            int(r[0]): (float(r[best_col]), float(r[lb_col]))
            for _, r in sheet.iloc[4:].dropna(subset=[0]).iterrows()
        }
    return out


# ── CLSPL loading (data / datam) ────────────────────────────────────────────

def load_clspl_instance(instance_id: int, source: str) -> dict:
    """
    Load one data/ or datam/ instance into canonical typed arrays.
    Returns {"instance", "source", "files_present", "parameters"}.
    """
    if source not in CLSPL_SOURCES:
        raise ValueError(f"load_clspl_instance handles {CLSPL_SOURCES}, got {source!r}")

    folder = TESTDATA_ROOT / source / f"test{instance_id:04d}"
    f = _Dir(folder)

    J, T, M = (int(float(x)) for x in _read_prn(f("INDEX.PRN"))[0])

    demand = _read_floats(f("P-BEDARF.PRN"))                                  # J x T
    capacity_rows = _read_floats(f("KAPAZ.PRN"))                              # M x T
    holding_cost = _read_floats(f("LAGKOST.PRN"))[0]                          # J
    setup_cost = [row[0] for row in _read_floats(f("RUESTK.PRN"))]            # J
    initial_inventory = _read_floats(f("L0.PRN"))[0]                          # J
    final_inventory = _read_floats(f("LT.PRN"))[0]                            # J
    overtime_rows = _read_floats(f("UEBER-KS.PRN"))                           # M x 1

    # RUESTZ / PRODKOEF are sparse triples (m, j, value), 1-indexed in the files.
    setup_time = [0.0] * J
    for m, j, st in _read_floats(f("RUESTZ.PRN")):
        setup_time[int(j) - 1] = st

    capacity_consumption = [1.0] * J
    for m, j, a in _read_floats(f("PRODKOEF.PRN")):
        capacity_consumption[int(j) - 1] = a

    # DIREKT-B is empty for single-level instances (all of data/datam in practice).
    bom_edges = [
        {"component": int(c) - 1, "parent": int(p) - 1, "ratio": r}
        for c, p, r in _read_floats(f("DIREKT-B.PRN"))
    ] if f.has("DIREKT-B.PRN") else []

    _validate_clspl(folder, J, T, M, demand, capacity_rows, holding_cost,
                    setup_cost, initial_inventory, final_inventory)

    return {
        "instance": f"{source}/test{instance_id:04d}",
        "source": source,
        "files_present": f.names(),
        "parameters": {
            "n_items": J,
            "n_periods": T,
            "n_machines": M,
            "demand": demand,
            "holding_cost": holding_cost,
            "setup_cost": setup_cost,
            "setup_time": setup_time,
            "capacity_per_period": capacity_rows[0],
            "overtime_cost": overtime_rows[0][0],
            "capacity_consumption_per_unit": capacity_consumption,
            "initial_inventory": initial_inventory,
            "final_inventory": final_inventory,
            "bom_edges": bom_edges,
        },
    }


def _validate_clspl(folder, J, T, M, demand, capacity_rows, holding_cost,
                    setup_cost, initial_inventory, final_inventory) -> None:
    """Shape checks — a malformed load must fail loudly, never reach the solver."""
    if M != 1:
        raise ValueError(f"{folder}: expected single-machine CLSPL, got M={M}")
    if len(demand) != J or any(len(row) != T for row in demand):
        raise ValueError(f"{folder}: demand is not {J}x{T}")
    if len(capacity_rows) != M or len(capacity_rows[0]) != T:
        raise ValueError(f"{folder}: capacity is not {M}x{T}")
    for name, arr in (
        ("holding_cost", holding_cost),
        ("setup_cost", setup_cost),
        ("initial_inventory", initial_inventory),
        ("final_inventory", final_inventory),
    ):
        if len(arr) != J:
            raise ValueError(f"{folder}: {name} has {len(arr)} entries, expected J={J}")


# ── enumeration ─────────────────────────────────────────────────────────────

def list_solved_ids(source: str) -> list[int]:
    """Instance IDs in `source` that have a published best-known solution."""
    return sorted(load_solution_maps()[source].keys())


def load_mlclsp_instance(instance_id: int) -> dict:
    """
    datab/ (Stadtler & Sürie 2000, test set B+) — NOT YET WIRED.

    A separate format profile: no KAPAZ/LAGKOST/RUESTK files at all. Capacity,
    holding cost and setup cost must be derived from auslast/mitt_bed/tbo/zfkoef
    via the formulas in that paper's sect. 4.2, and the underlying model is
    MLCLSP (branching BOM, multiple resources, no linked lot-sizes) rather than
    CLSPL. Scheduled as phase 2 once the data/datam path is proven end-to-end.
    """
    raise NotImplementedError(
        "datab is a separate format profile and model; phase 2. "
        "Use load_clspl_instance with source='data' or 'datam' for now."
    )
