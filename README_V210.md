# SquarePak V2.10 — Import the Ellsworth catalog

New command: `import-svg`. It reads David Ellsworth's Squares-in-Squares packing SVGs (`square-<n>.svg`, from https://kingbird.myphotos.cc/packing/squares.html), converts each into portfolio format, and saves the ones that beat your portfolio. It is a dry run unless you add `--apply`.

External data: the catalog is public and free to all participants, which Rule B.6 permits. Each SVG credits the packing's discoverers in its header comment. Keep the SVG folder with the project as the record of where the packings came from.

## How it works

The SVGs are hand-written: squares are drawn as filled rectangles and staircase paths placed by nested translate/rotate/scale transforms and `<use>` references. The importer:

1. expands the DTD entities (the exact side and angle values, 30 to 100 digits),
2. walks the drawing with the full transform and inherited fill, ignoring outlines and the white background,
3. splits each filled shape into unit squares, using an exact edge test for shapes with sub-unit offsets,
4. checks that the count equals n, then dilates by `--gap` (default 1e-9) so exact contacts become certifiable gaps,
5. validates with the exact SAT check before saving.

Tested on all 138 catalog files: 138 imported, all valid, every side matches the catalog to within 1e-6, and the emulated Kaggle check accepts all of them.

## Commands (Windows)

```bat
python -m squarepak import-svg --input-dir E:\ellsworth
python -m squarepak import-svg --input-dir E:\ellsworth --apply
python -u -m squarepak search-squeeze --start-n 2 --end-n 320 --time-per-n 30 --passes 2 --workers 15 --apply --output outputs\reports\v210_after_import.csv
python -m squarepak export --all --output outputs\submissions\submission.csv
python -m squarepak certify --metric metric\kaggle_metric.py --input outputs\submissions\submission.csv --workers 15 --fix --output outputs\submissions\submission_certified.csv
```

Upload `submission_certified.csv`.

## Measured on the construction test portfolio

113 of 138 puzzles improved, a gain of 0.423 (24.526 → 24.103), plus 0.0066 from monotone fill. Your real portfolio already beats these constructions in places, so expect a smaller gain.
