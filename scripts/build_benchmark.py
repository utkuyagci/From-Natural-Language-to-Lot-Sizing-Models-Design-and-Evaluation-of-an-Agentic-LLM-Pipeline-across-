"""
Build the unified lot sizing benchmark dataset.

Merges the per-variant problem files into a single, schema-normalised dataset
ordered by complexity, so that benchmark runs can be reported per category
(complexity axis) and per extension (modelling-feature axis).

The per-variant source files were merged once and then removed; the merged
dataset is the source of truth. `--validate` re-checks it against the taxonomy
below without needing those sources, so the dataset stays verifiable.

Usage:  python scripts/build_benchmark.py            # rebuild from sources
        python scripts/build_benchmark.py --validate # check the merged dataset
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "data" / "lot_sizing_benchmark.json"

SOURCES = [
    "lot_sizing_variants.json",
    "clsp_batch.json",
    "clspm.json",
    "cslp.json",
    "dlsp.json",
    "glsp.json",
    "lsp_boundary_inventory.json",
    "mlls_lt.json",
    "msls.json",
    "plsp.json",
]

# ── Taxonomy ───────────────────────────────────────────────────────────────────
# Two orthogonal axes per problem:
#   category / complexity_tier → the base model class (drives the run order)
#   extensions                 → cross-cutting modelling features, so a feature
#                                such as backlogging can be measured across tiers
#
# CATEGORIES is ordered: index = complexity tier, and the problem types inside
# each category are listed in the order they should be run.

CATEGORIES: list[tuple[str, list[str]]] = [
    ("single-item-uncapacitated", [
        "ULS (Uncapacitated Lot Sizing / Wagner-Whitin)",
        "ULS-B (Uncapacitated Lot Sizing with Backlogging)",
        "ULS-LS (Uncapacitated Lot Sizing with Lost Sales)",
        "ULS-IB (Uncapacitated Lot Sizing with non-zero boundary inventory)",
        "Perishable Lot Sizing (fixed shelf life)",
        "Lot Sizing with Remanufacturing (returns/recovery)",
    ]),
    ("single-item-capacitated", [
        "CLSP (Capacitated Lot Sizing, single item)",
        "CLSP-ST (Capacitated Lot Sizing with Startup Costs)",
    ]),
    ("multi-item", [
        "JRP (Joint Replenishment Problem)",
        "Green Lot Sizing (carbon emission cap)",
        "CLSP (Capacitated Lot Sizing, multi-item)",
        "CLSP-IB (Capacitated Lot Sizing with non-zero boundary inventory)",
        "CLSP-IB-SS (Capacitated Lot Sizing with non-zero boundary inventory and safety stock)",
        "CLSP-BATCH (Capacitated Lot Sizing with integer batches and minimum lot sizes)",
        "CLSPM (Capacitated Lot Sizing with parallel machines)",
        "SDST (Sequence-Dependent Setup Times/Costs)",
        "ELSP (Economic Lot Scheduling Problem, common-cycle)",
    ]),
    ("multi-level", [
        "MLLS (Multi-Level Lot Sizing, uncapacitated)",
        "MLLS-LT (Multi-Level Lot Sizing, assembly structure, with lead times)",
        "MLLS-LT (Multi-Level Lot Sizing, general structure, with lead times)",
        "Multi-Echelon Lot Sizing (serial supply chain)",
        "MLCLSP (Multi-Level Capacitated Lot Sizing)",
    ]),
    ("small-bucket", [
        "DLSP (Discrete Lot Sizing and Scheduling Problem)",
        "CSLP (Continuous Setup Lot Sizing Problem)",
        "PLSP (Proportional Lot Sizing and Scheduling Problem)",
        "GLSP (General Lot Sizing and Scheduling Problem)",
    ]),
    ("stochastic", [
        "Stochastic Lot Sizing (two-stage scenario)",
        "MSLS (Multi-Stage Stochastic Lot Sizing, scenario tree)",
    ]),
]

# Cross-cutting modelling features. A problem type carries every tag listed here.
EXTENSIONS: dict[str, list[str]] = {
    "ULS (Uncapacitated Lot Sizing / Wagner-Whitin)": [],
    "ULS-B (Uncapacitated Lot Sizing with Backlogging)": ["backlogging"],
    "ULS-LS (Uncapacitated Lot Sizing with Lost Sales)": ["lost-sales"],
    "ULS-IB (Uncapacitated Lot Sizing with non-zero boundary inventory)": ["boundary-inventory"],
    "Perishable Lot Sizing (fixed shelf life)": ["shelf-life"],
    "Lot Sizing with Remanufacturing (returns/recovery)": ["remanufacturing"],
    "CLSP (Capacitated Lot Sizing, single item)": [],
    "CLSP-ST (Capacitated Lot Sizing with Startup Costs)": ["startup-costs"],
    "JRP (Joint Replenishment Problem)": ["joint-replenishment"],
    "Green Lot Sizing (carbon emission cap)": ["emission-cap"],
    "CLSP (Capacitated Lot Sizing, multi-item)": ["setup-times"],
    "CLSP-IB (Capacitated Lot Sizing with non-zero boundary inventory)": [
        "boundary-inventory", "setup-times",
    ],
    "CLSP-IB-SS (Capacitated Lot Sizing with non-zero boundary inventory and safety stock)": [
        "boundary-inventory", "safety-stock", "setup-times",
    ],
    "CLSP-BATCH (Capacitated Lot Sizing with integer batches and minimum lot sizes)": [
        "batching", "minimum-lot-size", "boundary-inventory",
    ],
    "CLSPM (Capacitated Lot Sizing with parallel machines)": ["parallel-machines", "setup-times"],
    "SDST (Sequence-Dependent Setup Times/Costs)": ["sequence-dependent-setups", "backlogging"],
    "ELSP (Economic Lot Scheduling Problem, common-cycle)": ["cyclic-schedule"],
    "MLLS (Multi-Level Lot Sizing, uncapacitated)": ["bill-of-materials"],
    "MLLS-LT (Multi-Level Lot Sizing, assembly structure, with lead times)": [
        "bill-of-materials", "lead-times",
    ],
    "MLLS-LT (Multi-Level Lot Sizing, general structure, with lead times)": [
        "bill-of-materials", "lead-times",
    ],
    "Multi-Echelon Lot Sizing (serial supply chain)": ["multi-echelon"],
    "MLCLSP (Multi-Level Capacitated Lot Sizing)": ["bill-of-materials"],
    "DLSP (Discrete Lot Sizing and Scheduling Problem)": ["setup-carryover", "startup-costs"],
    "CSLP (Continuous Setup Lot Sizing Problem)": ["setup-carryover", "startup-costs"],
    "PLSP (Proportional Lot Sizing and Scheduling Problem)": [
        "setup-carryover", "startup-costs", "setup-times",
    ],
    "GLSP (General Lot Sizing and Scheduling Problem)": [
        "setup-carryover", "sequence-dependent-setups", "minimum-lot-size",
    ],
    "Stochastic Lot Sizing (two-stage scenario)": ["stochastic-demand"],
    "MSLS (Multi-Stage Stochastic Lot Sizing, scenario tree)": ["stochastic-demand", "backlogging"],
}

# Short slug per problem type, used to build instance ids for the older records.
SLUGS: dict[str, str] = {
    "ULS (Uncapacitated Lot Sizing / Wagner-Whitin)": "uls",
    "ULS-B (Uncapacitated Lot Sizing with Backlogging)": "uls-b",
    "ULS-LS (Uncapacitated Lot Sizing with Lost Sales)": "uls-ls",
    "Perishable Lot Sizing (fixed shelf life)": "perishable",
    "Lot Sizing with Remanufacturing (returns/recovery)": "remanufacturing",
    "CLSP (Capacitated Lot Sizing, single item)": "clsp-single",
    "CLSP-ST (Capacitated Lot Sizing with Startup Costs)": "clsp-st",
    "JRP (Joint Replenishment Problem)": "jrp",
    "Green Lot Sizing (carbon emission cap)": "green",
    "CLSP (Capacitated Lot Sizing, multi-item)": "clsp-multi",
    "SDST (Sequence-Dependent Setup Times/Costs)": "sdst",
    "ELSP (Economic Lot Scheduling Problem, common-cycle)": "elsp",
    "MLLS (Multi-Level Lot Sizing, uncapacitated)": "mlls",
    "Multi-Echelon Lot Sizing (serial supply chain)": "multi-echelon",
    "MLCLSP (Multi-Level Capacitated Lot Sizing)": "mlclsp",
    "Stochastic Lot Sizing (two-stage scenario)": "stoch-2stage",
}

TIER_OF: dict[str, int] = {}
CATEGORY_OF: dict[str, str] = {}
ORDER_OF: dict[str, int] = {}
for _tier, (_cat, _types) in enumerate(CATEGORIES, start=1):
    for _rank, _pt in enumerate(_types):
        TIER_OF[_pt] = _tier
        CATEGORY_OF[_pt] = _cat
        ORDER_OF[_pt] = _rank

# ── Size extraction ────────────────────────────────────────────────────────────
# The older records carry no num_items / num_periods. Recover them from the prose
# where the phrasing is unambiguous; leave null rather than guess.

_ITEM_PATTERNS = [
    r"\b(\d+)\s+different items\b",
    r"\b(\d+)\s+(?:items?|products?|echelons?|stocking points?)\b",
    r"\bproduces\s+(\d+)\b",
    # serial BOM: one item per level, e.g. "a 3-level bill-of-materials"
    r"\b(\d+)-level bill-of-materials\b",
]
_PERIOD_PATTERNS = [
    r"horizon of\s+(\d+)\s+periods?\b",
    r"\bover\s+(\d+)\s+(?:periods?|months?|weeks?|days?)\b",
]
_SINGLE_ITEM = r"\bsingle (?:product|item|perishable product)\b"


def _extract(question: str, patterns: list[str]) -> int | None:
    for pat in patterns:
        m = re.search(pat, question)
        if m:
            return int(m.group(1))
    return None


def _infer_sizes(item: dict) -> tuple[int | None, int | None]:
    q = item["en_question"]
    num_items = _extract(q, _ITEM_PATTERNS)
    if num_items is None and re.search(_SINGLE_ITEM, q):
        num_items = 1
    return num_items, _extract(q, _PERIOD_PATTERNS)


def _size_token(num_items: int | None, num_periods: int | None) -> str:
    """Instance-id size token. ELSP is continuous-time and has no periods."""
    parts = []
    if num_items is not None:
        parts.append(f"{num_items:02d}i")
    if num_periods is not None:
        parts.append(f"{num_periods:02d}t")
    return "x".join(parts) or "na"


# ── Build ──────────────────────────────────────────────────────────────────────

FIELD_ORDER = [
    "instance_id", "category", "complexity_tier", "problem_type", "extensions",
    "difficulty", "key_features", "num_items", "num_periods", "num_machines",
    "num_slots_per_period", "num_nodes", "num_scenarios",
    "en_question", "en_answer", "answer_provenance", "source",
]


def normalise(item: dict, fallback_index: int) -> dict:
    pt = item["problem_type"]
    if pt not in TIER_OF:
        raise KeyError(f"problem_type not in taxonomy: {pt!r}")

    num_items = item.get("num_items")
    num_periods = item.get("num_periods")
    if num_items is None or num_periods is None:
        inferred_items, inferred_periods = _infer_sizes(item)
        num_items = num_items if num_items is not None else inferred_items
        num_periods = num_periods if num_periods is not None else inferred_periods

    instance_id = item.get("instance_id")
    if not instance_id:
        slug = SLUGS[pt]
        size = _size_token(num_items, num_periods)
        instance_id = f"{slug}/{size}_{fallback_index:02d}"

    record = dict(item)
    record.update({
        "instance_id": instance_id,
        "category": CATEGORY_OF[pt],
        "complexity_tier": TIER_OF[pt],
        "extensions": EXTENSIONS[pt],
        "num_items": num_items,
        "num_periods": num_periods,
    })
    ordered = {k: record[k] for k in FIELD_ORDER if k in record}
    ordered.update({k: v for k, v in record.items() if k not in ordered})
    return ordered


def validate() -> int:
    """Check the merged dataset against the taxonomy. Returns an exit code."""
    if not OUTPUT.exists():
        print(f"missing dataset: {OUTPUT}")
        return 1

    records = json.loads(OUTPUT.read_text())
    problems: list[str] = []

    ids = [r.get("instance_id") for r in records]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        problems.append(f"duplicate instance_id: {duplicates}")
    if any(not i for i in ids):
        problems.append("record(s) missing instance_id")

    for r in records:
        pt = r.get("problem_type")
        if pt not in TIER_OF:
            problems.append(f"{r.get('instance_id')}: unknown problem_type {pt!r}")
            continue
        if r.get("category") != CATEGORY_OF[pt]:
            problems.append(
                f"{r['instance_id']}: category {r.get('category')!r} "
                f"!= {CATEGORY_OF[pt]!r}"
            )
        if r.get("complexity_tier") != TIER_OF[pt]:
            problems.append(
                f"{r['instance_id']}: tier {r.get('complexity_tier')} != {TIER_OF[pt]}"
            )
        if r.get("extensions") != EXTENSIONS[pt]:
            problems.append(f"{r['instance_id']}: extensions do not match taxonomy")
        if r.get("en_answer") is None:
            problems.append(f"{r['instance_id']}: no reference answer")

    tiers = [r.get("complexity_tier") for r in records]
    if tiers != sorted(t for t in tiers if t is not None):
        problems.append("records are not ordered by complexity tier")

    if problems:
        print(f"FAILED — {len(problems)} problem(s):")
        for p in problems:
            print(f"  {p}")
        return 1

    print(f"OK — {len(records)} problems, taxonomy consistent, ordered by tier")
    return 0


def build() -> None:
    records: list[dict] = []
    per_type_counter: dict[str, int] = {}

    for name in SOURCES:
        path = ROOT / name
        if not path.exists():
            raise FileNotFoundError(f"missing source file: {path}")
        for item in json.loads(path.read_text()):
            pt = item["problem_type"]
            per_type_counter[pt] = per_type_counter.get(pt, 0) + 1
            records.append(normalise(item, per_type_counter[pt]))

    # Reject duplicates before they reach a benchmark run.
    seen_ids = [r["instance_id"] for r in records]
    duplicates = {i for i in seen_ids if seen_ids.count(i) > 1}
    if duplicates:
        raise ValueError(f"duplicate instance_id: {sorted(duplicates)}")

    records.sort(key=lambda r: (
        r["complexity_tier"],
        ORDER_OF[r["problem_type"]],
        r["num_items"] or 0,
        r["num_periods"] or 0,
        r["instance_id"],
    ))

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n")

    print(f"wrote {len(records)} problems → {OUTPUT.relative_to(ROOT)}\n")
    for tier, (cat, _) in enumerate(CATEGORIES, start=1):
        rows = [r for r in records if r["category"] == cat]
        types = len({r["problem_type"] for r in rows})
        print(f"  tier {tier}  {cat:<26} {len(rows):>3} problems, {types} variants")

    missing = [r["instance_id"] for r in records
               if r["num_items"] is None or r["num_periods"] is None]
    if missing:
        print(f"\n  size not recoverable from prose ({len(missing)}): {missing}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true",
                        help="Validate the merged dataset instead of rebuilding.")
    args = parser.parse_args()

    if args.validate:
        sys.exit(validate())
    build()
