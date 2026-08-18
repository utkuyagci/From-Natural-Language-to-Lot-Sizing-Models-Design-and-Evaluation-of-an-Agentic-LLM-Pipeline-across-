#!/usr/bin/env python
"""
Build a manifest of CLSPL benchmark instances (data/clsp_data/testdata/{data,datam}).

The manifest is an INDEX, not a conversion: it records which instances exist,
where their raw .PRN directories live, and their published best-known objective
and lower bound. The instance data itself is never rewritten — the pipeline's
loader reads the original files at run time.

Only instances with a published solution are included; without one there is no
ground truth to score against.

Usage:
  # Everything (1221 instances)
  python scripts/build_clsp_manifest.py

  # A stratified smoke set: smallest instances, near-exact ground truth
  python scripts/build_clsp_manifest.py --max-items 6 --max-gap-pct 1 \
      --limit 10 --output data/clsp_manifest_smoke.json

Filters:
  --sources     data,datam       which pools to include
  --max-items   J <= N           cap problem size
  --max-periods T <= N
  --max-gap-pct (best-lb)/lb*100 <= X   prefer near-exact ground truth
  --limit N     stratified sample of N, balanced across (source, J, T) shapes
"""
import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from lot_sizing_agent.adapters.clsp_loader import (  # noqa: E402
    CLSPL_SOURCES,
    TESTDATA_ROOT,
    load_clspl_instance,
    load_solution_maps,
)

REPO_ROOT = Path(__file__).parent.parent

_CITATION = {
    "data": (
        "Sürie, C. (2002). Description of CLSPL Test Instances. TU Darmstadt. "
        "Underlying instances from Trigeiro, W.W., Thomas, L.J., McClain, J.O. (1989). "
        "Capacitated lotsizing with setup times. Management Sci. 35, 353-366."
    ),
    "datam": (
        "Sürie, C. (2002). Description of CLSPL Test Instances. TU Darmstadt. "
        "Item-aggregated variant of the Trigeiro et al. (1989) phase III instances."
    ),
}


def stratified_sample(items: list[dict], limit: int, seed: int) -> list[dict]:
    """Sample `limit` items spread as evenly as possible across (source, J, T)."""
    buckets: dict[tuple, list[dict]] = defaultdict(list)
    for it in items:
        buckets[(it["source"], it["n_items"], it["n_periods"])].append(it)

    rng = random.Random(seed)
    for b in buckets.values():
        rng.shuffle(b)

    picked: list[dict] = []
    keys = sorted(buckets.keys())
    while len(picked) < limit and any(buckets[k] for k in keys):
        for k in keys:
            if buckets[k] and len(picked) < limit:
                picked.append(buckets[k].pop())
    return picked


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--sources", default=",".join(CLSPL_SOURCES))
    ap.add_argument("--max-items", type=int, default=None)
    ap.add_argument("--max-periods", type=int, default=None)
    ap.add_argument("--max-gap-pct", type=float, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", default="data/clsp_manifest.json")
    args = ap.parse_args()

    sources = [s.strip() for s in args.sources.split(",") if s.strip()]
    for s in sources:
        if s not in CLSPL_SOURCES:
            ap.error(f"unknown source {s!r}; choose from {CLSPL_SOURCES}")

    solutions = load_solution_maps()
    items: list[dict] = []
    skipped_gap = skipped_size = 0

    for source in sources:
        for instance_id in sorted(solutions[source]):
            best, lb = solutions[source][instance_id]
            gap_pct = round(100 * (best - lb) / lb, 6) if lb else 0.0

            if args.max_gap_pct is not None and gap_pct > args.max_gap_pct:
                skipped_gap += 1
                continue

            # Load once to record shape and to prove the instance parses; the
            # arrays are not stored in the manifest, only their dimensions.
            payload = load_clspl_instance(instance_id, source)
            p = payload["parameters"]

            if args.max_items is not None and p["n_items"] > args.max_items:
                skipped_size += 1
                continue
            if args.max_periods is not None and p["n_periods"] > args.max_periods:
                skipped_size += 1
                continue

            folder = TESTDATA_ROOT / source / f"test{instance_id:04d}"
            items.append({
                "id": payload["instance"],
                "source": source,
                "instance_id": instance_id,
                "instance_path": str(folder.relative_to(REPO_ROOT)),
                "problem_type": "CLSPL (Capacitated Lot Sizing with Linked Lot-Sizes)",
                "category": "multi-item",
                "difficulty": "NP-hard",
                "n_items": p["n_items"],
                "n_periods": p["n_periods"],
                "n_machines": p["n_machines"],
                "en_answer": best,
                "lower_bound": lb,
                "gap_pct": gap_pct,
                "citation": _CITATION[source],
                "answer_verification": (
                    f"Published best-known objective {best} with lower bound {lb} "
                    f"(gap {gap_pct}%). "
                    + ("Matches the bound exactly — effectively proven optimal."
                       if gap_pct <= 1e-9 else
                       "NOT proven optimal: the pipeline legitimately may beat this "
                       "value, but an objective below the lower bound indicates an "
                       "unsound formulation.")
                ),
            })

    print(f"{len(items)} instances passed filters "
          f"(skipped {skipped_gap} on gap, {skipped_size} on size)")

    if args.limit and len(items) > args.limit:
        items = stratified_sample(items, args.limit, args.seed)
        items.sort(key=lambda it: it["id"])
        print(f"stratified-sampled down to {len(items)} (seed={args.seed})")

    shapes: dict[tuple, int] = defaultdict(int)
    for it in items:
        shapes[(it["source"], it["n_items"], it["n_periods"])] += 1
    print("shape distribution (source, J, T):")
    for k in sorted(shapes):
        print(f"  {k} -> {shapes[k]}")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(items, indent=2))
    print(f"wrote {out} ({len(items)} instances)")


if __name__ == "__main__":
    main()
