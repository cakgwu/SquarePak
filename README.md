# SquarePak V2.2 — Construction Propagation

V2.2 adds independently generated configurations derived from **your existing SquarePak portfolio**. It does not import competitors’ submissions or packing banks. It retains V2.1 diagonal search, GPU hybrid search, export and audit.

## Installation

Back up `outputs/portfolio` and `outputs/submissions`. Overlay the project source, but keep your existing portfolio and submissions. Python 3.10 and the `tf210-py310` environment remain supported. Propagation runs on CPU and does not require TensorFlow GPU.

## Commands

```powershell
python -m pytest -q
python -m squarepak search-propagation --start-n 2 --end-n 100 --remove-depth 3 --extend-depth 3 --output outputs\reports\v22_dry.csv
python -m squarepak search-propagation --start-n 2 --end-n 100 --remove-depth 3 --extend-depth 3 --apply --output outputs\reports\v22_applied.csv
python -m squarepak score --max-n 1000
python -m squarepak export --all --output outputs\submissions\submission_v22.csv
python -m squarepak audit --input outputs\submissions\submission_v22.csv
```

For full-range propagation, first run diagonal enumeration over the larger range, or seed missing configurations using `fill-missing` (which can add many grid entries). Propagation uses existing portfolio entries as seeds, so it cannot discover far-away n values when no seed exists nearby. A 1..1000 dry run with 1000 seeds can take considerable CPU time.

## Construction families

* **Square removal:** Beam search removes up to `--remove-depth` boundary squares and recomputes enclosing bounds. No resizing, overlap, or coordinate import.
* **L-extension:** Embed the normalized parent in an integer frame, append squares in a right column and top row. This is a safe, simple baseline extension, not the more sophisticated continuous fault-line construction.
* **Symmetry:** Reflect or rotate a parent packing before extension to explore alternate anchors. Rigid transformations preserve geometry; they do not improve enclosing side by themselves.
* **Reusable blocks:** The existing portfolio packings are the blocks from which propagation starts. Multi-block composition is deferred to a future release.

Each candidate passes strict float64 SAT geometry validation. Only strict improvements can replace portfolio entries. The default is a dry run.

## Important limitations

* The current propagation is deliberately conservative and may find no new improvements on an already optimized portfolio.
* The export/audit workflow and the local-vs-official Kaggle score discrepancy remain unchanged.
* Do not treat dry-run projected gain as an official Kaggle score.
