# Results layout

```
results/
├── experiments/<experiment>/<config>/rep-NN/
│   ├── manifest.json    what produced this run (see below)
│   ├── results.json     full per-problem records
│   ├── summary.json     aggregates incl. by_category / by_extension
│   └── problems/        one file per problem
└── archive/<date>_<name>/    frozen runs, NOT comparable to current results
```

**Every run must carry a `manifest.json`.** It records the dataset path + hash, the
resolved model per node, the prompt and pipeline variant, and the git commit. A run
that cannot say what produced it is unusable when writing up.

**`rep-NN`, not `seed-NN`.** No RNG seed is set anywhere — only `temperature=0`,
and providers remain nondeterministic at 0. These are replicates, not seeded runs.
Run-to-run σ on pass rate is ≈1.5pp, so differences below ~4pp need ≥3 replicates.

**Naming.** Experiments are prefixed by the axis they vary: `model-*`, `prompt-*`,
`arch-*`. Configs are named for what deviates from the baseline (`all-flash`,
`formulator-pro`). Live experiment dirs carry no date — it lives in the manifest, so
a sweep resumed the next day continues into the same directory. Archived runs do
carry dates, since they are frozen.

## Archive warning

`archive/2026-07-06_*` and `archive/2026-09-18_multi-run-5x-synthetic-36` ran on the
**old 36-problem dataset**, before the 90-problem `lot_sizing_benchmark.json` existed.
Their numbers are not comparable to anything under `experiments/`. Check the
`n_problems` field before quoting any of them.

## Known caveats in current results

- The three `model-ablation` runs are **retrofitted** — models were inferred from
  filenames and run output; the git commit at run time was not recorded.
- They predate the verdict taxonomy, so `success` means "the code ran", not "the
  answer is correct". Re-score before quoting: `success` and correctness differ by
  up to 24 points (all-flash: 91% ran, 68% correct).
- `formulator-pro/rep-01` has no `problems/` directory — agent-only runs did not
  write per-problem files at the time.
