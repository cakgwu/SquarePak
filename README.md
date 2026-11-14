# SquarePak V1.4 — Independent Discovery Edition
# Copyright (C) Christian A. Kenyeres. All rights reserved.

This release generates packing configurations **without importing other competitors' solutions**. It preserves the previous SquarePak geometry, validation, portfolio, scoring, plotting, and submission features. It adds a reproducible, randomized multi-start row-layout search and optional fixed-angle LP refinement. A 5-square constructive diamond remains the strongest guaranteed non-grid seed in this release.

## Environment

Python 3.10, NumPy, SciPy, and existing TensorFlow 2.10 Windows environment are supported. Discovery is CPU-only; `doctor` can detect an RTX 3090 but **does not accelerate optimization**. No GPU search, full rotation-aware multi-start solver, or below-23 score is claimed.

## Install

1. Back up `E:\PycharmProjects\SquarePak`, especially `outputs\portfolio` and `outputs\submissions`.
2. Overlay the contents of this ZIP onto your project root. The ZIP does not include an `outputs` directory.
3. From your active `tf210-py310` environment:

```powershell
python -m pytest -q
python -m squarepak doctor
python -m squarepak score --max-n 1000
python -m squarepak discover --start-n 2 --end-n 20 --trials 200 --seed 42 --lp
python -m squarepak report --max-n 1000
python -m squarepak export --all --output outputs/submissions/submission_independent_v14.csv
python -m squarepak audit --input outputs/submissions/submission_independent_v14.csv
```

`discover` considers the existing saved solution, the grid, the independently derived five-square construction (n=5), and randomized row layouts. It saves only strictly better, locally validated solutions. `--lp` optionally refines the best candidate for n<=150. `--trials` controls the number of randomized constructions *per n*. Results are deterministic for a given seed and existing portfolio.

## Larger runs

```powershell
python -m squarepak discover --start-n 2 --end-n 100 --trials 500 --seed 2026 --lp
python -m squarepak fill-missing --max-n 1000
```

**Important:** The heuristic is exploratory and may not improve most grid layouts. The target score below 23.0 is a long-term research objective, not a measured outcome of this release. Full-portfolio baseline scores are approximately 28.94 unless additional improvements are discovered. Kaggle's official validator and leaderboard are authoritative.

## Provenance and safety

All new solutions have sources `independent-random-rows`, `grid`, `constructive-five-diamond`, or `lp-translation`; external CSV imports are not used by `discover`. Legacy `import-csv` remains available for the user's own previous CSV backups; `merge-sources` from the previous release has been removed from the CLI. The portfolio is only updated by `save_best` after validation and strict side-length improvement.
