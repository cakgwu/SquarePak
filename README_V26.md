# SquarePak V2.6 — Feasibility-First Contact Search

**Competition objective:** independently construct valid square packings with an **official Kaggle score below 21.0**. This release does **not** establish that score; the last user-reported local estimate is **23.333594067**. The gap to the target is more than **2.333594067** score points. Official scoring requires Kaggle submission.

## What's new

- `search-feasible`: a nonlinear local optimizer with *signed* separating-axis constraints, rather than V2.5's unsigned gap constraints.
- Every accepted candidate passes the independent exact SAT validator; invalid proposals are rejected and never saved.
- Backtracking fractions from 1 down to 1/256 help recover valid partial movements from imperfect SLSQP results.
- Adaptive trust radii across restarts, diagnostics, ETA, CSV reporting, and dry-run-by-default behavior.
- Keeps `search-contact` and all older CLI commands.
- No competitor coordinates are imported. Starts come from the locally generated portfolio (or the package's grid fallback).

## Windows installation

Back up your `outputs` folder first. Extract this archive and copy its `squarepak`, `tests`, and configuration files into `E:\PycharmProjects\SquarePak`. Preserve `outputs\portfolio` and existing submissions.

From an activated `tf210-py310` prompt:

```bat
python -m pytest -q
python -u -m squarepak search-feasible --start-n 10 --end-n 30 --groups 12 --group-size 8 --restarts 2 --trust 0.12 --diagnostics --output outputs\reports\v26_dry.csv
```

If the dry run produces meaningful **validated** gains, apply them:

```bat
python -u -m squarepak search-feasible --start-n 10 --end-n 30 --groups 12 --group-size 8 --restarts 2 --trust 0.12 --apply --output outputs\reports\v26_applied.csv
python -m squarepak score --max-n 1000
```

## Validation results

- 79 automated tests passed locally (including 3 V2.6 tests).
- Synthetic loose two-square packing: enclosing side **4.000 -> 2.140**, with exact SAT validation.
- CLI smoke run n=10–12: **0 errors, 0 improvements**. It used a default portfolio, **not** the user's optimized portfolio.

## Limitations

The signed separating-axis constraints are conservative: they tend to preserve existing contact topology, so this release does **not** solve the global rearrangement challenge. SLSQP can still propose invalid geometry; exact validation remains the final gate. This is a safer optimizer, not evidence that the competition score will fall below 21.0. For larger score gains, independent construction searches and contact-topology changes will likely be necessary.
