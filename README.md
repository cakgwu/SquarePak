# SquarePak V2.3 — Two-block Geometric Composition

V2.3 adds an independent, conservative fault-line composition search while preserving V2.2 propagation, diagonal enumeration, GPU routines, and live diagonal progress. **This is a two-block bounding-box construction, not an interlocking fault-line optimizer or SLP refinement.** No competitor coordinates are imported.

## Installation

Back up your existing `outputs/portfolio` and submissions. Extract the ZIP and copy the `squarepak` package and `pyproject.toml` over the existing project, leaving your current `outputs` directory intact. Compatible with Python 3.10 / `tf210-py310`. Composition is CPU-only.

## Dry run first

```bat
python -u -m squarepak search-composition --start-n 1 --end-n 1000 --max-block 80 --grid-widths 5 --output outputs\reports\v23_dry.csv
```

`--max-block` is the maximum existing portfolio packing size used as a reusable component; `--grid-widths` controls rectangular grid widths tested around sqrt(remaining squares). The command prints progress for each puzzle, elapsed time and approximate ETA. It is safe by default (no portfolio changes).

## Apply only if improvements appear

```bat
python -u -m squarepak search-composition --start-n 1 --end-n 1000 --max-block 80 --grid-widths 5 --apply --output outputs\reports\v23_applied.csv
python -m squarepak score --max-n 1000
python -m squarepak export --all --output outputs\submissions\submission_v23.csv
python -m squarepak audit --input outputs\submissions\submission_v23.csv
```

The composition search uses a fixed snapshot of your portfolio as seeds. It generates grid rectangles and positions blocks across nonoverlapping bounding-box fault lines, centered along the shared axis. It analytically rejects candidates that cannot improve the enclosing side, and independently validates the best candidate for each puzzle before saving. `--apply` saves only strictly improved, validated layouts.

## Limits and expectations

- The existing portfolio must be present in `outputs/portfolio`; the packaged project does **not** contain your 23.3699978457 Kaggle submission or later improved portfolio.
- This initial V2.3 implementation does not perform interlocking blocks, continuous fault-line offsets, mixed 45-degree *internal* block search beyond existing portfolio components, or sequential linear programming. Those remain future development.
- Two bounding-box-separated blocks may find **zero improvements** over strong diagonal layouts. A 2..30 smoke test with an empty portfolio found zero improvements; do not assume this version will reach 22.
- Local scoring and Kaggle scoring must be compared using the exported CSV. The code does not resolve the prior discrepancy.
- Full-range output is only 500,500 rows if the portfolio contains all 1,000 puzzle sizes. Use `python -m squarepak fill-missing --max-n 1000` if needed.

## Testing

```bat
python -m pytest -q
```

