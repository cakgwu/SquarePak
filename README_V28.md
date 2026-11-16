# SquarePak V2.8 — Independent global construction search

This is a full project release. The new `search-global` command constructs complete unit-square arrangements from scratch using shelf and tapered-row families, with multiple short-row placements and horizontal offsets. It does not read competitor coordinates. Every accepted candidate is independently validated with exact float64 SAT geometry. Search is dry-run by default; `--apply` saves only strict improvements.

**Goal:** official Kaggle score below **19.0**. This is an aspiration, not a validated achievement. These shelf families are conservative baselines and may not outperform the diagonal portfolio; further rotated/mixed-family research is needed.

## Windows commands

From `E:\PycharmProjects\SquarePak` after extracting the release and preserving `outputs\portfolio`:

```bat
python -m pytest -q
python -u -m squarepak search-global --start-n 10 --end-n 50 --width-span 8 --variants 4 --diagnostics --output outputs\reports\v28_dry.csv
```

If and only if meaningful gains are found, add `--apply` to the command to save them.

For a broader scan:

```bat
python -u -m squarepak search-global --start-n 2 --end-n 1000 --width-span 8 --variants 4 --output outputs\reports\v28_all.csv
```

The CSV separates attempted, SAT-validated, invalid and side-pruned candidate counts. Side-pruned candidates were never SAT tested; `valid` therefore counts checked competitive candidates only. `best_constructed_side` is blank when none beat the incumbent. The `score` command is a local estimate, not an official Kaggle evaluation.

Keep your original portfolio and submit only after `export --all` and `audit` followed by official Kaggle evaluation.
