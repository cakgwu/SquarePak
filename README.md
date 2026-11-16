# SquarePak V2.11

Square-packing toolkit for Kaggle's **Squares in Squares** competition: pack n unit squares (n = 1..1000) into the smallest square. Built for Windows / PyCharm / Python 3.10 / TensorFlow 2.10 / RTX 3090.

**Current score: 22.8098651034 on Kaggle**, matching the local `certify` total exactly, with 0 puzzles rejected.

Packings come from SquarePak's own search and construction code, plus one public research source: David Ellsworth's Squares-in-Squares catalog (V2.10). No competitors' submissions are imported.

## Current commands

| Command | Version | What it does |
|---|---|---|
| `search-extend` | V2.11 | Grows record packings to large n with grid strips (L-extension). See [README_V211.md](README_V211.md). |
| `import-svg` | V2.10 | Imports the Ellsworth catalog SVGs. See [README_V210.md](README_V210.md). |
| `certify` | V2.9.1 | Checks a submission with Kaggle's official metric and fixes borderline contacts. See [README_V29.md](README_V29.md). |
| `search-squeeze` | V2.9 | Fast squeeze optimizer with neighbor transfer and monotone fill. See [README_V29.md](README_V29.md). |

Before every upload:

```bat
python -m squarepak export --all --output outputs\submissions\submission.csv
python -m squarepak certify --metric metric\kaggle_metric.py --input outputs\submissions\submission.csv --workers 15 --fix --output outputs\submissions\submission_certified.csv
```

Upload `submission_certified.csv`.

## Version history

| Version | Summary | Score |
|---|---|---|
| V1.0 | Local-first, reproducible packing project for PyCharm + RTX 3090, portable to RunPod later | |
| V1.1 | Windows / PyCharm / TensorFlow 2.10 upgrade. Keeps the `squarepak` package and `outputs/portfolio` layout | |
| V1.2 | Competitive optimization workbench. Incremental upgrade; keep `outputs/portfolio` | |
| V1.3 | Constructive packing discovery | |
| V1.4 | Independent Discovery Edition: randomized multi-start row-layout search, optional fixed-angle LP refinement, 5-square diamond seed | |
| V1.6 | GPU-first optimizer | |
| V1.7 | Independent GPU hybrid search | |
| V1.8 | Geometric repair (experimental) | |
| V2.0 | Portfolio-wide GPU search and score attribution | |
| V2.1 | Independently enumerated 45° diagonal-strip constructions; rotation-aware search | |
| V2.5 | Contact-aware nonlinear search | |
| V2.6 | Feasibility-first contact search | |
| V2.7 | Destroy-and-repair beam search | |
| V2.8 | Independent global construction search | 23.334 (local estimate) |
| V2.9 | Fast squeeze and neighbor transfer (`search-squeeze`) | 23.302 local / 23.337 Kaggle |
| V2.9.1 | `certify` with the official metric; `export --safety-gap` | Kaggle now matches local |
| V2.10 | Import the Ellsworth catalog (`import-svg`) | 22.958 Kaggle |
| V2.11 | L-extension of record packings (`search-extend`) | **22.810 Kaggle** |

Notes:

* The V2.9 gap between local (23.302) and Kaggle (23.337) came from puzzles Kaggle's interval check could not certify. Kaggle scores those as the plain grid. `certify` (V2.9.1) finds them before upload.
* V2.8's `search-global` builds only axis-parallel layouts, which can never beat the grid. It is kept for compatibility.

## External data

* **Ellsworth catalog** (V2.10): https://kingbird.myphotos.cc/packing/squares.html. It is public and free to all participants, which competition rule B.6 permits. Each SVG credits the packing's discoverers. Keep the SVG folder with the project as the record of where those packings came from.
* **Couzo square-packing records** (planned; not imported yet): https://github.com/franciscouzo/square-packing. Packings for about 30 puzzles (n = 102–307) that improve on the Friedman/Ellsworth catalogue as fetched on 2026-09-25. Each puzzle comes as `n<N>.txt` exact coordinates plus an `n<N>.svg` picture. The repository states no license, so record its URL as the source.
* **Official metric** (`metric/kaggle_metric.py`): from https://www.kaggle.com/code/metric/squares-in-squares.