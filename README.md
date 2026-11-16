# SquarePak V2.4 — Sparse Sequential Linear Programming (SLP)

Built on SquarePak V2.3. Retains all previous commands. **No portfolio files are included.**

## What's new

`search-slp` refines independently generated packings using sparse linear programs. It optimizes center positions and optionally rotations, linearizing the rotated-square support functions and maintaining separating-axis constraints for nearby squares. Each proposed update is independently validated using the full float64 separating-axis test. Invalid or non-improving candidates are never saved. Trust regions and backtracking limit nonlinear linearization error. The command defaults to a dry run and prints per-n progress and ETA.

This is a *local* optimizer, not a guarantee of improvement. A fixed separating-axis choice may limit achievable gains; full rotation constraints are nonlinear. It uses the CPU (SciPy HiGHS), not the GPU. Larger n can take substantial time.

## Install

Back up `outputs/portfolio` first. Copy the updated `squarepak` package into your existing project; retain your portfolio. Python 3.10 / SciPy >=1.9, <1.14.

## Suggested runs

First try 2..50, dry run:

```bat
python -u -m squarepak search-slp --start-n 2 --end-n 50 --iterations 8 --trust 0.04 --angle-trust 0.01 --output outputs\reports\v24_dry.csv
```

Then apply only if it finds improvements:

```bat
python -u -m squarepak search-slp --start-n 2 --end-n 50 --iterations 8 --trust 0.04 --angle-trust 0.01 --apply --output outputs\reports\v24_applied.csv
```

Expand in batches (e.g. 51..200) before attempting 1000. `--no-rotation` allows translation-only testing. `--clearance` defaults to 1e-8. Do not use the same report filename for different batches.

```bat
python -m squarepak score --max-n 1000
python -m squarepak export --all --output outputs\submissions\submission_v24.csv
python -m squarepak audit --input outputs\submissions\submission_v24.csv
```

The local float64 audit is not official Kaggle certification. Your last confirmed official score was 23.3699978457; compare against a fresh official submission after auditing.
