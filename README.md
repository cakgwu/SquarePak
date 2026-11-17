# SquarePak V2.14

Square-packing toolkit for Kaggle's **Squares in Squares** competition: pack n unit squares (n = 1..1000) into the smallest square. Built for Windows / PyCharm / Python 3.10 / TensorFlow 2.10 / RTX 3090.

**Current score: 22.3463188667 on Kaggle**, matching the local `certify` total exactly, with 0 puzzles rejected.

Packings come from SquarePak's own search and construction code, plus public research sources: David Ellsworth's Squares-in-Squares catalog (V2.10) and Francisco Couzo's square-packing records and certificate catalogue (V2.12–V2.13), and the jlevy/squares witness archive (V2.14). No competitors' submissions are imported.

## Current commands

| Command | Version | What it does |
|---|---|---|
| `import-yaml` | V2.14 | Imports jlevy/squares `Witness/v2` files (`n-NNN.yaml`, corner or centre form; needs PyYAML). Dry run by default. |
| `import-cert` | V2.13 | Imports exact rational `n<N>.cert` witnesses (`x y tan(θ/2)`), e.g. Couzo's `certificates/best/`. Dry run by default. |
| `import-txt` | V2.12 | Imports Couzo square-packing `n<N>.txt` files. Dry run by default; `--recursive` searches subfolders. |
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
| V2.12 | Import Couzo square-packing records (`import-txt`) | |
| V2.13 | Import exact rational certificates (`import-cert`) | **22.346 Kaggle** |
| V2.14 | Import jlevy/squares witnesses (`import-yaml`) | |

Notes:

* The V2.9 gap between local (23.302) and Kaggle (23.337) came from puzzles Kaggle's interval check could not certify. Kaggle scores those as the plain grid. `certify` (V2.9.1) finds them before upload.
* V2.8's `search-global` builds only axis-parallel layouts, which can never beat the grid. It is kept for compatibility.

## External data

* **Ellsworth catalog** (V2.10): https://kingbird.myphotos.cc/packing/squares.html. It is public and free to all participants, which competition rule B.6 permits. Each SVG credits the packing's discoverers. Keep the SVG folder with the project as the record of where those packings came from.
* **Couzo square-packing records** (V2.12, `import-txt`): https://github.com/franciscouzo/square-packing. Record packings credited to Francisco Couzo, as `n<N>.txt` files (`# n`, `# s`, then `x y theta` per square, theta in radians). The repository also holds a bound catalogue for n up to 10000 and certificate files. Its README says counts above 324 are not published while the Kaggle competition runs. The repository states no license, so record its URL as the source.
  * `certificates/best/` (V2.13, `import-cert`): 1089 exact rational witnesses covering n=1–10000 (720 with n ≤ 1000). Each `n<N>.cert` has a header `n side` and rows `x y t` with t = tan(θ/2). The catalogue's `manifest.json` and `README.md` give the source, construction and certificate credits for each packing. Many witnesses come from other authors (for example Kearney and Shiu, PingYou Ltd), so cite the manifest rather than Couzo alone. Keep `best/` (with `SHA256SUMS`) alongside the project as the record of where they came from.
* **jlevy/squares witnesses** (V2.14, `import-yaml`): https://github.com/jlevy/squares, folder `packing/witnesses/known-best/`. Best-known packings for n = 1–324 in the `packing.squares:Witness/v2` YAML format, each citing its source in the file. The Squares Project website (https://squaremath.org/) credits each result. Rational and decimal witnesses are supported; algebraic-number witnesses are reported as failed.
* **Official metric** (`metric/kaggle_metric.py`): from https://www.kaggle.com/code/metric/squares-in-squares.
