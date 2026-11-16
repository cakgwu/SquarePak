# SquarePak V2.9 — Fast squeeze and neighbor transfer

New command: `search-squeeze`. It is a dry run by default; `--apply` saves only strict, exactly validated improvements.

## What it does

1. **Monotone fill (instant).** If puzzle n+1 has a smaller side than puzzle n, drop one square from n+1. Removing a square cannot create an overlap, so every result is valid by construction. It runs top-down so gains cascade. Disable with `--no-monotone`.
2. **Self squeeze.** Fix the side L and minimise a smooth overlap penalty with L-BFGS. The penalty is the squared SAT penetration depth per nearby pair, plus squared wall violations, with an analytic gradient (checked against finite differences in the tests). An outer loop bisects L downward.
3. **Neighbor transfer.** Seed n from the n+1 packing minus one square (corner, wall, and random choices) or from the n-1 packing plus one square placed in the largest holes. Each seed is solved directly at the incumbent side, then squeezed further.

## Feasibility guarantee

The optimiser works on squares inflated by `1 + eps` (`eps = 2e-7`). If every inflated overlap is below `eps/2`, the true unit squares are provably separated. Every result is then re-checked with SquarePak's exact SAT validator (`tolerance=0`) before it is accepted or saved. The side cost of the inflation is about `eps * L`, which is negligible.

## Windows commands

From `E:\PycharmProjects\SquarePak`, keeping `outputs\portfolio`:

```bat
python -m pytest -q
python -u -m squarepak search-squeeze --start-n 2 --end-n 100 --time-per-n 30 --workers 6 --output outputs\reports\v29_dry.csv
```

Add `--apply` once the dry run shows gains. Full sweep, several hours with 6 workers:

```bat
python -u -m squarepak search-squeeze --start-n 2 --end-n 1000 --time-per-n 60 --passes 2 --workers 6 --apply --output outputs\reports\v29_all.csv
python -m squarepak export --all --output outputs\submissions\submission.csv
python -m squarepak audit --input outputs\submissions\submission.csv
```

Options:

| Option | Default | Meaning |
|---|---|---|
| `--time-per-n` | 30 | Seconds per puzzle per pass |
| `--passes` | 2 | Repeat passes; stops early when a pass finds nothing |
| `--order` | desc | `desc` lets n+1 gains flow down to n within a single-worker pass |
| `--seeds` | 6 | Removal and insertion starts per neighbor |
| `--workers` | 1 | Parallel processes. Each pass then uses a snapshot, so gains cascade between passes, not within one |
| `--no-monotone` | off | Skip the monotone fill |
| `--verbose` | off | Also print puzzles with no gain |

## Measured on SquarePak's own constructions (grid + 45° diagonal, max_corner 14)

| Test | Result |
|---|---|
| Monotone fill, n = 1..1000 | 158 puzzles improved; full score 25.622 → 24.529 |
| n = 19 self squeeze | 4.91421 → 4.88675 |
| n = 37 self squeeze, 20 s | 6.62132 → 6.59867 |
| n = 39 transfer from n = 40 | 6.91421 → 6.82843 |
| n = 54 transfer from n = 55 | 7.91421 → 7.91249 |
| Penalty + gradient, n = 950 | 0.7 ms per evaluation |

## Limits

* This is a local method. Rigid, jammed packings (the plain grid, many 45° constructions) do not move under squeezing or shaking. Those need new constructions (V2.10: tilted strips) or a better neighbor.
* Gains depend on the incumbent. Packings produced by your earlier optimizers, which are rarely fully jammed, are the best inputs.
* Local float64 scoring and SAT checks are not the official metric. Certify with Kaggle's metric before submitting.
* Pure numpy/scipy. Installing `numba` is not required.

## Note on V2.8

`search-global` builds only axis-parallel layouts. A square of side less than k+1 holds at most k² axis-parallel unit squares, so it can never beat the grid. It is kept for compatibility; don't spend compute on it.

## V2.9.1: certify with the official metric

Kaggle charges the grid score for any puzzle its interval-arithmetic check cannot certify. Your local validator can't detect those cases. Check before every upload:

```bat
pip install mpmath
python -m squarepak export --all --output outputs\submissions\submission.csv
python -m squarepak certify --metric metric\kaggle_metric.py --input outputs\submissions\submission.csv --workers 15 --fix --output outputs\submissions\submission_certified.csv
```

`certify` prints each rejected puzzle and its reason, the official total, and writes `outputs\reports\certify.csv`. With `--fix`, each rejected puzzle is retried with dilation 1e-9 to 1e-5, and every puzzle in `submission_certified.csv` has passed Kaggle's own check. Upload that file.

`export` also takes `--safety-gap` (default 1e-10).
