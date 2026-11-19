# SquarePak V2.16

Square-packing toolkit for Kaggle's **Squares in Squares** competition: pack n unit squares (n = 1..1000) into the smallest square. Built for Windows / PyCharm / Python 3.10 / TensorFlow 2.10 / RTX 3090.

**Current score: 22.3360030326 on Kaggle**, matching the local `certify` total exactly, with 0 puzzles rejected.

Packings come from SquarePak's own search and construction code plus public research catalogues: David Ellsworth's Squares-in-Squares catalog (V2.10), Francisco Couzo's square-packing records and certificate catalogue (V2.12–V2.13), and the jlevy/squares witness archive (V2.14). The Couzo catalogue includes packings that originated in or refine public Kaggle notebooks (311 of its reference entries for n ≤ 1000 credit Kaggle authors); per-packing credits are in its `certificates/best/manifest.json` and `reference_seeds.json`. No competitor submission files are imported directly.

## Current commands

| Command | Version | What it does |
|---|---|---|
| `search-basin` | V2.15 | Basin hopping on chosen puzzles: perturbs the best packing, relaxes hundreds of copies at a smaller side on the GPU (TensorFlow), then polishes and proves the best ones on the CPU. Dry run by default. |
| `import-yaml` | V2.14 | Imports jlevy/squares `Witness/v2` files (`n-NNN.yaml`, corner or centre form; needs PyYAML). Dry run by default. |
| `import-cert` | V2.13 | Imports exact rational `n<N>.cert` witnesses (`x y tan(θ/2)`), e.g. Couzo's `certificates/best/`. Dry run by default. |
| `import-txt` | V2.12 | Imports Couzo square-packing `n<N>.txt` files. Dry run by default; `--recursive` searches subfolders. |
| `search-extend` | V2.11 | Grows record packings to large n with grid strips (L-extension). |
| `import-svg` | V2.10 | Imports the Ellsworth catalog SVGs. |
| `certify` | V2.9.1 | Checks a submission with Kaggle's official metric and fixes borderline contacts. |
| `search-squeeze` | V2.9 | Fast squeeze optimizer with neighbor transfer and monotone fill. |

All import and search commands are dry runs unless you add `--apply`. With `--apply`, only strict improvements that pass the exact overlap check are saved, and each one is saved as soon as it is found. Imports add a 1e-9 relative spacing (`--gap`) so exact contacts become gaps Kaggle can certify.

## Typical workflow

```bat
rem 1. Import public records (dry run first, then --apply)
python -m squarepak import-svg  --input-dir E:\PycharmProjects\SquarePakExternalData\ellsworth --apply
python -m squarepak import-txt  --input-dir E:\PycharmProjects\SquarePakExternalData\couzo --recursive --apply
python -m squarepak import-cert --input-dir E:\PycharmProjects\SquarePakExternalData\couzo\certificates\best --apply
python -m squarepak import-yaml --input-dir E:\PycharmProjects\SquarePakExternalData\jlevy\packing\witnesses\known-best --apply

rem 2. Grow records to larger n, then polish only after new packings arrive
python -m squarepak search-extend --apply
python -u -m squarepak search-squeeze --start-n 2 --end-n 1000 --time-per-n 30 --passes 2 --workers 15 --apply --output outputs\reports\squeeze.csv

rem 3. Optional: GPU basin hopping on the puzzles furthest behind the best known
python -m squarepak search-basin --self-test
python -u -m squarepak search-basin --top-gaps 20 --minutes 15 --workers 15 --apply
python -m squarepak search-extend --apply

rem 4. Before every upload
python -m squarepak export --all --output outputs\submissions\submission.csv
python -m squarepak certify --metric metric\kaggle_metric.py --input outputs\submissions\submission.csv --workers 15 --fix --output outputs\submissions\submission_certified.csv
```

Upload `submission_certified.csv`. Its "Official-metric total" is the score Kaggle will show.

Command notes:

* `search-squeeze` minimises an overlap penalty with L-BFGS at a fixed side, bisects the side downward, and tries neighbour transfer (n+1 minus a square, n−1 plus a square). It is a local method: packings that are already jammed do not move, so run it only after imports or new constructions.
* `search-extend` places a non-integer packing P (side s0) in the corner of a box of side s0 + m and fills the L-shaped border with grid squares, giving n0 + m·⌊s0⌋ + m·⌊s0+m⌋ squares. It runs in seconds over all n.
* `certify` runs each puzzle through Kaggle's own metric (needs `pip install mpmath`); `--fix` retries rejected puzzles with dilation 1e-9 to 1e-5.
* `search-basin` targets single puzzles. `--n 335` or `--n 335,644,696` picks them; `--top-gaps K` picks the K furthest behind the best-known side in `squarepak/data/best_known.json`. `--minutes` is the time budget per puzzle. Each round lowers the side by a step from 0.0005 to 0.016, makes `--batch` perturbed copies (jitter, region shake, swap, block rotation, remove-and-reinsert), relaxes them with Adam on the GPU for `--steps` steps, and sends the `--polish` lowest-energy copies to the CPU workers. Those are solved again in float64, proven with the inflated-square test and checked by the exact validator, so GPU float32 rounding never decides feasibility. A success is squeezed further and saved at once with `--apply`. Run `search-extend` after a gain, since a better mid-size packing can improve larger n through L-extension.
* `search-basin --seeds K` picks targets by total payoff instead of single-puzzle gap. For every puzzle behind the best-known side it adds the puzzle's own gain to the gain on every larger puzzle that `search-extend` could grow from it (L-extension plus monotone fill), then searches the top K. `--list` prints the ranking (or the `--top-gaps` list) and exits without searching. Puzzles already at the best-known side are skipped, because improving them means beating a published record; `--include-records` ranks them too, assuming a side gain of `--seed-probe` (default 0.005). Run `search-extend --apply` after any gain so it reaches the larger puzzles.
* `search-basin --watch` opens a live window. The left panel shows the saved best packing for the current n. The right panel shows each round's best trial copy, after the GPU relax, inside the smaller target box: blue squares fit, red squares still overlap a neighbour or the wall (darker red means deeper overlap). The title turns green when an improvement is found. `--watch-every K` redraws every K rounds; `--watch-frames DIR` also saves each frame as a PNG. `python -m squarepak plot --n 335` draws a saved packing to `outputs/packing.png`.
* `search-basin --self-test` checks that TensorFlow sees the GPU, that the GPU energy and gradient match the CPU code, that a small relax produces a feasible packing, and reports throughput. Run it first. `--backend cpu` runs without TensorFlow (perturb, then CPU polish only).
* GPU setup: TensorFlow 2.10 is the last release with native Windows GPU support. It needs CUDA 11.2 and cuDNN 8.1 (for example `conda install -c conda-forge cudatoolkit=11.2 cudnn=8.1.0`) and NumPy below 2. TensorFlow is imported only by `search-basin` with the GPU backend; every other command runs without it.
* Worker count: physical CPU cores minus one (15 on an i9-12900K). Everything except `search-basin`'s relax step is CPU-only.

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
| V2.14 | Import jlevy/squares witnesses (`import-yaml`) | **22.336 Kaggle** |
| V2.15 | GPU basin hopping (`search-basin`), best-known reference for `--top-gaps` | **22.3359 Kaggle** |
| V2.15.1 | Live view for `search-basin` (`--watch`) | — |
| V2.16 | `search-basin --seeds` ranking by propagated gain, `--list` | — |

Notes:

* The V2.9 gap between local (23.302) and Kaggle (23.337) came from puzzles Kaggle's interval check could not certify. Kaggle scores those as the plain grid. `certify` (V2.9.1) finds them before upload.
* V2.8's `search-global` builds only axis-parallel layouts, which can never beat the grid. It is kept for compatibility.

## External data

* **Ellsworth catalog** (V2.10): https://kingbird.myphotos.cc/packing/squares.html. It is public and free to all participants, which competition rule B.6 permits. Each SVG credits the packing's discoverers. Keep the SVG folder with the project as the record of where those packings came from.
* **Couzo square-packing records** (V2.12, `import-txt`): https://github.com/franciscouzo/square-packing. Record packings credited to Francisco Couzo, as `n<N>.txt` files (`# n`, `# s`, then `x y theta` per square, theta in radians). The repository also holds a bound catalogue for n up to 10000 and certificate files. Its README says counts above 324 are not published while the Kaggle competition runs. The repository states no license, so record its URL as the source.
  * `certificates/best/` (V2.13, `import-cert`): 1089 exact rational witnesses covering n=1–10000 (720 with n ≤ 1000). Each `n<N>.cert` has a header `n side` and rows `x y t` with t = tan(θ/2). The catalogue's `manifest.json` and `README.md` give the source, construction and certificate credits for each packing. Many witnesses come from other authors (for example Kearney and Shiu, PingYou Ltd), so cite the manifest rather than Couzo alone. Keep `best/` (with `SHA256SUMS`) alongside the project as the record of where they came from.
* **jlevy/squares witnesses** (V2.14, `import-yaml`): https://github.com/jlevy/squares, folder `packing/witnesses/known-best/`. Best-known packings for n = 1–324 in the `packing.squares:Witness/v2` YAML format, each citing its source in the file. The Squares Project website (https://squaremath.org/) credits each result. Rational and decimal witnesses are supported; algebraic-number witnesses are reported as failed.
* **Best-known reference** (V2.15, `squarepak/data/best_known.json`): best-known side for n = 1–1000, compiled from the sources above and the Kaggle leaderboard comparison. It is used only to choose `--top-gaps` targets and contains no coordinates.
* **Official metric** (`metric/kaggle_metric.py`): from https://www.kaggle.com/code/metric/squares-in-squares.
