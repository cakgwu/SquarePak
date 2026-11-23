# SquarePak V2.20.5

Square-packing toolkit for Kaggle's **Squares in Squares** competition: pack n unit squares (n = 1..1000) into the smallest square. Built for Windows / PyCharm / Python 3.10 / TensorFlow 2.10 / RTX 3090.

**Current score: 22.2485067253 on Kaggle** (after the Living Atlas import and polish-angles).

Packings come from SquarePak's own search and construction code plus public research catalogues: David Ellsworth's Squares-in-Squares catalog (V2.10), Francisco Couzo's square-packing records and certificate catalogue (V2.12–V2.13), and the jlevy/squares witness archive (V2.14). The Couzo catalogue includes packings that originated in or refine public Kaggle notebooks (311 of its reference entries for n ≤ 1000 credit Kaggle authors); per-packing credits are in its `certificates/best/manifest.json` and `reference_seeds.json`. No competitor submission files are imported directly.

## Current commands

| Command | Version | What it does |
|---|---|---|
| `search-insert` | V2.20 | Adds one square at a time: takes the best packing at the top of each band (the largest n below side m) and searches for a packing of n + 1 squares at a side just under m, where the public best is still the plain grid. Dry run by default. |
| V2.20.1 | `search-insert --shake-radius`, `--shake-strength`, `--shake-share`, `--spread-share`, `--lr-start`, `--lr-end` (defaults unchanged); the settings are printed at the start of each run | — |
| V2.20.2 | `search-insert --lp-finish K` (default 4): the K lowest-energy copies each round also go through the exact fixed-angle LP of polish-angles, and a copy now counts as a fit at any exact side below the current side of n, not only at or below the target | — |
| V2.20.3 | `search-insert` logs the smallest side the LP finish reached (overall and in the latest round) and its distance from the current side of n, on each progress line and on the final no-fit line | — |
| V2.20.4 | `search-insert --lp-turn K` (default 2), `--lp-turn-seconds` (60), `--lp-turn-within` (1e-4): copies whose LP side is within 1e-4 of the current side also get polish-angles' angle turns (angle classes, then single tilted squares, 2e-3 to 2e-5 rad) | — |
| V2.20.5 | `search-insert` keeps the closest arrangement found for each n (`--near-dir`, default outputs/insert_near: n556.npz and the table near_miss.csv) and starts the next run from it (`--near-share`, `--near-jitter`, `--no-near`); the saved near-miss also gets the angle turns every round; at the end it reports the longest line of upright squares in the near-miss, which proves a lower bound on that arrangement's side | — |
| `polish-angles` | V2.19 | Exact fixed-angle linear program on saved packings: minimises the side over all square positions with angles fixed, then tries turning groups of equally tilted squares (angle classes), then single tilted squares. Dry run by default. |
| `search-band` | V2.17 | Builds new layouts from blueprints (straight, double and V-shaped bands of tilted squares, with upright corner blocks), then polishes, proves and squeezes them. Aimed at puzzles whose gap needs a different arrangement, not polish. Dry run by default. |
| `search-basin` | V2.15 | Basin hopping on chosen puzzles: perturbs the best packing, relaxes hundreds of copies at a smaller side on the GPU (TensorFlow), then polishes and proves the best ones on the CPU. Dry run by default. |
| `import-npz` | V2.19.3 | Imports Living Atlas `nNNN.npz` packings (NumPy arrays `xy` centres, `th` angles in radians, `L` side). Dry run by default. |
| `import-yaml` | V2.14 | Imports `Witness/v2` YAML files: jlevy/squares `n-NNN.yaml` and, since V2.16.1, BuddenPing `pingyou-nNNN-rational.yaml` (corner or centre form; needs PyYAML). Dry run by default. |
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

rem 4. Optional: new arrangements for the large-n gaps (different blueprints, not polish)
python -m squarepak search-band --seeds 20 --list
python -u -m squarepak search-band --seeds 20 --minutes 20 --workers 15 --apply
python -m squarepak search-extend --apply

rem 5. Before every upload
python -m squarepak export --all --output outputs\submissions\submission.csv
python -m squarepak certify --metric metric\kaggle_metric.py --input outputs\submissions\submission.csv --workers 15 --fix --output outputs\submissions\submission_certified.csv
```

Upload `submission_certified.csv`. Its "Official-metric total" is the score Kaggle will show.

Command notes:

* `search-squeeze` minimises an overlap penalty with L-BFGS at a fixed side, bisects the side downward, and tries neighbour transfer (n+1 minus a square, n−1 plus a square). It is a local method: packings that are already jammed do not move, so run it only after imports or new constructions.
* `search-extend` places a non-integer packing P (side s0) in the corner of a box of side s0 + m and fills the L-shaped border with grid squares, giving n0 + m·⌊s0⌋ + m·⌊s0+m⌋ squares. It runs in seconds over all n.
* `certify` runs each puzzle through Kaggle's own metric (needs `pip install mpmath`); `--fix` retries rejected puzzles with dilation 1e-9 to 1e-5.
* `import-npz --input-dir FOLDER` reads `nNNN.npz` files, one puzzle each, as published by malyshevdanil's Living Atlas of Tight Packings: `xy` holds the n centres, `th` the n angles in radians and `L` the side. Files are opened with pickling disabled, so they can only hold plain arrays. A file whose name says another n than the squares it holds is rejected. Each packing is spread by `--gap` (default 1e-9), checked with the exact overlap test and saved only if it beats the portfolio, with `--apply`. `--recursive` also searches subfolders.
* `import-csv --input FILE_OR_FOLDER` reads competition-format submission files (columns id, n, square_id, x, y, angle), such as the `submission.csv` output of a public Kaggle notebook. With a folder it reads every .csv in it and keeps the smallest valid side per n. Each puzzle is checked separately: one with missing or repeated squares, or that fails the exact overlap check, is rejected and reported, and the rest are kept. Positions are spread by `--gap` (default 1e-9) as with the other importers. Dry run unless `--apply`; `--verbose` also lists puzzles that do not beat the portfolio. Check the competition rules before submitting packings that other competitors published, and credit their notebooks.
* `search-basin` targets single puzzles. `--n 335` or `--n 335,644,696` picks them; `--top-gaps K` picks the K furthest behind the best-known side in `squarepak/data/best_known.json`. `--minutes` is the time budget per puzzle. Each round lowers the side by a step from 0.0005 to 0.016, makes `--batch` perturbed copies (jitter, region shake, swap, block rotation, remove-and-reinsert), relaxes them with Adam on the GPU for `--steps` steps, and sends the `--polish` lowest-energy copies to the CPU workers. Those are solved again in float64, proven with the inflated-square test and checked by the exact validator, so GPU float32 rounding never decides feasibility. A success is squeezed further and saved at once with `--apply`. Run `search-extend` after a gain, since a better mid-size packing can improve larger n through L-extension.
* `search-basin --seeds K` picks targets by total payoff instead of single-puzzle gap. For every puzzle behind the best-known side it adds the puzzle's own gain to the gain on every larger puzzle that `search-extend` could grow from it (L-extension plus monotone fill), then searches the top K. `--list` prints the ranking (or the `--top-gaps` list) and exits without searching. Puzzles already at the best-known side are skipped, because improving them means beating a published record; `--include-records` ranks them too, assuming a side gain of `--seed-probe` (default 0.005). Run `search-extend --apply` after any gain so it reaches the larger puzzles.
* `search-basin --watch` opens a live window. The left panel shows the saved best packing for the current n. The right panel shows each round's best trial copy, after the GPU relax, inside the smaller target box: blue squares fit, red squares still overlap a neighbour or the wall (darker red means deeper overlap). The title turns green when an improvement is found. `--watch-every K` redraws every K rounds; `--watch-frames DIR` also saves each frame as a PNG. `python -m squarepak plot --n 335` draws a saved packing to `outputs/packing.png`.
* `search-basin --self-test` checks that TensorFlow sees the GPU, that the GPU energy and gradient match the CPU code, that a small relax produces a feasible packing, and reports throughput. Run it first. `--backend cpu` runs without TensorFlow (perturb, then CPU polish only).
* `search-band` tries different arrangements rather than polishing the one you have. A blueprint describes a layout. V2.18 has eight shapes (`--shapes`, comma list; the default is every shape except `v`):

  | Shape | Layout |
  |---|---|
  | `straight` | One band of tilted squares crossing the box; angle 45 is the diagonal. Your large-n packings are this shape. |
  | `double` | Two parallel straight bands. |
  | `v` | Two arms meeting at a vertex near the bottom wall. In the V2.17 overnight run on 20 puzzles (n = 373–861) it never came within 0.17 of the saved sides, so it is no longer in the default list. |
  | `corner` | A band that starts at the bottom-left corner and stops partway (`extent`, 15–100% of the way across), so tilted squares are used only where the box is tight. |
  | `herringbone` | A straight band whose two halves tilt opposite ways (+tilt and -tilt). |
  | `patch` | A rectangle of tilted squares standing on the bottom wall, with upright blocks ("banks") on either side and above (patch-and-bank). |
  | `composition` | Two rectangles in opposite corners, each with its own diagonal band and upright fill; the rest upright. |
  | `stacks` | (V2.19, opt-in) An L frame of two wide patches of leaning stacks: columns of squares tilted 3-12 degrees, 3-9 rows wide, along the left wall and the bottom, upright squares elsewhere. |
  | `lframe` | (V2.19, opt-in) The same frame with steeper (12-25 degree), narrower (3-6 row) bands. |
  | `redesign` | Keeps your current best packing, clears one square region (half-size 1.2–6) and rebuilds it, either tilted squares first then upright squares on the region's own lattice, or the reverse. |

  Each blueprint also sets the band angle, the tilt of its squares, the strip width in rows, its offset, and the shape's own sizes (V vertex and height, double-band spacing, corner extent, patch position and size, rectangle sizes, redesign region).

  Each round it:
  1. picks one shape and draws `--candidates` blueprints of it. About 60% are small mutations of that shape's best layouts so far; the rest are fresh.
  2. builds each at side L_build = saved side + that shape's margin, on the CPU workers. The tilted zones split the box into regions; each region is filled with upright squares on the grid aligned to whichever box corner fits most there (a block flush against two walls); a strip along each band is kept clear and tilted squares are swept into the tilted zones. Overlaps up to `--tol` (default 0.05) are allowed at this stage.
  3. with `--backend gpu` (the default), relaxes all the layouts together on the GPU (Adam, `--steps`).
  4. sends the `--polish` least-overlapping layouts to the CPU workers: each is solved in float64 at L_build, checked by the exact validator, then squeezed for `--squeeze-seconds`.
  5. saves any result smaller than the saved side at once with `--apply`.

  Margins (V2.18). Each shape has its own place on the ladder 0, 0.005, 0.01, 0.02, 0.04, 0.06, 0.10, 0.15 (redesign starts at 0.005, the others at 0.02). A round in which no layout holds n squares moves that shape one step up; a round with any valid layout moves it one step down. L_build is always capped just below the next whole number. At or above it a plain grid already fits all n squares, so a layout built there can only squeeze back to the grid side. That is what happened to every V layout in the V2.17 run, which used margins up to 0.25.

  Reading the log: every round line names the shape in brackets and reports how many blueprints held n squares, how many became valid, and the best side any new layout has reached. Each puzzle ends with "best side by shape", so you can see which shapes come close and drop the rest with `--shapes`.

  Targets are chosen as in `search-basin`: `--n` (one puzzle or a comma list), `--top-gaps K` or `--seeds K`, with `--list` to print them and exit. `--watch` shows the saved best on the left and the newest layout on the right. It works for any n from 2 to 1000 except perfect squares, but is meant for n of about 50 and up. Building a layout takes 0.3–1.7 s at n=335 depending on the shape, longer at larger n, so give large n more `--minutes`.
  The V-shaped bands, corner-block fill and opposite-corner compositions follow the method described in dostashev/square-packing, and patch-and-bank follows the description in the BuddenPing/PingYou n=302 certificate (see External data). SquarePak grows upright blocks greedily per region instead of choosing them with an integer program, and polishes with the L-BFGS squeeze instead of a fixed-angle linear program. Composition rectangles are filled with SquarePak's own band construction, not with a library of record rectangle packings.
* V2.19 additions to `search-band`: every valid layout now gets an exact fixed-angle LP finish after its squeeze (see `polish-angles`), and `--lp-seconds S` adds S seconds of angle-class trials per layout. Layouts that still hold fewer than n squares after their bands are filled get an end-cap pass: the layout is rasterised, free spots at least about 0.5 from every square and wall are found with a distance transform, and squares are tried there upright, at the band tilt, and at 45 degrees. `stacks` and `lframe` must be asked for with `--shapes`. In V2.19 tests on n=335 they held 335 squares only with the builder's overlap allowance (0.05); with no overlap allowed they held 316-325, fewer than a plain 18 x 18 grid (324) at the low end, and none relaxed to a valid packing in 8 minutes. The raster sweep that places tilted squares leaves up to 0.07 between neighbours, which costs most in wide patches.
* `search-insert` (V2.20). For the box side m, the band is n = (m-1)^2 + 1 to m^2 - 1. The frontier N is the largest n in the band whose saved side is below m; above it the saved packings are the plain grid, and none of the shrinking searches can start from a grid. In the best-known reference, 421 non-square n are still at the grid, from about m^2 - m + 3 to m^2 - 1 in every band. search-insert takes the frontier packing (the parent), keeps the side fixed at L_t = (current side of N + 1) - `--gap` (default 0.001), and tries to fit one more square:
  * Each round builds `--batch` copies: the parent spread evenly over the L_t box or left in its corner, the new square dropped near one of the emptiest points (angle 0, 45 degrees, its neighbour's angle or random), and in half the copies the squares within 1.5-3.5 of that point shaken loose.
  * The copies are relaxed at side L_t with Adam and a cosine learning rate on the penalty energy of search-basin (`--steps`, default 2000): on the GPU with `--backend gpu`, or in float64 on the CPU workers with `--backend cpu`. The `--polish` lowest-energy copies go to the float64 L-BFGS proof (squeeze.solve_at, inflated squares) and then the exact validator.
  * On success the new packing is squeezed for `--squeeze-seconds`, saved with `--apply`, becomes the parent, and the next n is tried, up to `--max-adds` per band. A band ends when a square does not fit within `--minutes`.
  * Before each try, the Karakus lower bound s(n) >= 1/2 + sqrt(n - floor(sqrt n) + 1/4) (non-square n >= 8) is checked; if L_t is below it, no packing can exist and the band ends.
  * `--bands` takes a side, a list or a range (default 32 down to 13); `--n` instead works on given puzzles, each built from the saved n - 1. `--list` prints each band's frontier, the next target and its room under the bound.
  * `--watch` opens a live window: the parent on the left; on the right, every `--watch-steps` Adam steps, the copy closest to fitting, with the new square in orange and squares still overlapping in red. With `--backend cpu` the window updates once per round, after the relax.
  * V2.20 tests: from scratch it found n = 5 (side 2.70712) from the 2 x 2 grid and n = 10 (3.70711) from the 3 x 3 grid, both the known records to within the squeeze time. Started from only the 7 x 7 grid with `--backend cpu`, band 8 grew to n = 54 (sides 7.807, 7.881, 7.980, 7.979, 7.993) and stopped at 55, whose record is 7.95; the published records for 50-54 are smaller, so chaining from a grid is not enough on its own. Its real targets are your record packings at each band's frontier. Successful sides are usually only just under m: run `polish-angles --n` on the new puzzles, then `search-extend`, which copies a better n + 1 down to n.
  * Settings (V2.20.1; defaults as in V2.20): `--shake-radius 1.5,3.5` (squares within a distance drawn per copy between these two values of the new square are shaken), `--shake-strength 0.08` (normal noise on their positions and angles), `--shake-share 0.5` (share of copies shaken), `--spread-share 0.6` (share of copies with the parent spread over the box, the rest left in a corner), `--lr-start 0.02` and `--lr-end 2e-5` (Adam learning rate, cosine decay, on the GPU and the CPU). First run on band 30 (n = 876 from n = 875, side 29.999, 10 min, defaults): no fit; the lowest relaxed energy fell from 9.8e-6 to 6.3e-6, an overlap of about 0.0025.
  * Band 24 tuning (n = 556 from n = 555, 10 min each, no fits): best relaxed energy 3.3e-7 with the defaults; 1.0e-7 with `--gap 0.0002`; 7.5e-8 with `--steps 5000 --batch 256`; 1.2e-7 with `--lr-start 0.05 --lr-end 2e-6`; worse with the wide strong shake (1.2e-6), spread only (1.1e-6) or corner only (7.0e-7); 1.7e-9 with all of gap, steps, batch, shake and `--lr-end 2e-6` together. At 30 min with `--gap 0.00005`: 1.5e-10 without the wide shake, 6.2e-10 with it; still no fit. An energy of 1.5e-10 is a leftover overlap of about 1e-5, which the float64 L-BFGS check (squeeze.solve_at) gives up on when a 150-step chunk lowers the energy by less than 0.1 %.
  * LP finish (V2.20.2, `--lp-finish K`, default 4): the K lowest-energy copies of each round also go to the exact fixed-angle LP of polish-angles (angles fixed, one separating axis per nearby pair, minimise the side over all centres, repeated up to 12 times). It removes small overlaps exactly: in tests, n = 5 with every square pulled 0.01 % inwards came back at 2.707107, and n = 54 and n = 552 with 2e-5 position noise came back valid in 0.02-0.04 s. Any copy whose exact side is below the current side of n counts as a fit, whatever the target side was.
  * Band 24 with the LP finish (V2.20.2, 30 min, `--gap 0.00005 --steps 5000 --batch 256 --lr-start 0.05 --lr-end 2e-6 --polish 30`): no fit in 30 rounds, lowest relaxed energy 1.3e-10, so on 120 near-fits the fixed-angle LP could not reach a side below 24. Since V2.20.3 the log shows how far above the current side the best LP side is, e.g. `best LP side 24.000012345 (+1.23e-05 from the current side)`: a few 1e-5 above means only angle changes are missing; 1e-3 or more means the copies are far from fitting however small their energy.
  * Band 24 with the LP side logged (V2.20.3, 10 min, same settings): no fit; best LP side 24.000000347, only 3.5e-7 above 24, so with the angles left as the relax set them the copies are 3.5e-7 too big.
  * Angle turns (V2.20.4): the up to `--lp-turn` copies per round whose LP side is within `--lp-turn-within` (default 1e-4) of the current side go to polish-angles' polish() for `--lp-turn-seconds` (default 60): the translation LP, then turning each angle class, then each tilted square, by +/-2e-3, 5e-4, 1e-4, 2e-5 rad, keeping a turn when the LP side falls. Test: n = 5 with the middle square turned 3e-3 rad off 45 degrees, where the translation LP alone gives 2.7071100, comes back at 2.7071068 and valid. The round's log gets a line `angle turns on K copies within 0.0001: best side ...`.
  * Band 24 with angle turns (V2.20.4, 20 min): no fit; the turns took the closest copies from 5e-5 to 8.6e-7 above 24 and stalled there.
  * Near-misses (V2.20.5). Each time the LP finish or the angle turns reach a smaller side for n that is still not below the current side, that arrangement (all n squares) is saved as `<near-dir>/n<n>.npz` and its row in `<near-dir>/near_miss.csv` is updated (near side, current side, distance, longest upright line, time, how it was found). The next run for n starts from it: `--near-share` (default 0.5) of each batch is the near-miss scaled into the target box with position noise `--near-jitter` (default 1e-3; angles a fifth of that), half of those with a stronger local shake, and the near-miss itself gets the angle turns every round. `--no-near` starts fresh but still saves. At the end of each n the log prints the saved near-miss's longest line of upright squares: k upright squares crossed by one horizontal (or vertical) line cannot overlap, so their widths add up and that arrangement has side at least k, whatever the other squares do. If k equals the grid side, the near-miss cannot fit below it unless that line is broken up, however close its LP side is.
  * The GPU path uses the same TensorFlow relaxer as search-basin; it was tested here with a stand-in relaxer (no TensorFlow in the build environment), so run `search-basin --self-test` first on a new machine.
* `polish-angles` runs one puzzle per CPU worker for `--minutes`. Since V2.19.1 it keeps at most `--workers` puzzles in flight; if a worker process dies (which on Windows breaks the whole pool), it restarts the workers, reruns the puzzles that were running one at a time in their own process, and skips any puzzle whose worker dies twice, leaving its saved packing unchanged. Each line starts with a [done/total] counter. `--n` takes a puzzle, a comma list or a range (`--n 330-1000`). Each LP solve stops after 60 s. Since V2.19.6, a puzzle still running `--hang-limit` minutes after it started (default 2 x `--minutes` + 2) is treated as hung: the workers are stopped, that puzzle is skipped with its saved packing unchanged, the other puzzles that were running go again, and the run carries on. In earlier runs n = 458, 497 and 860 hung this way and stalled the whole run. With every angle fixed and one separating axis chosen per nearby pair (the edge normal of either square with the largest gap), non-overlap is linear in the centres, so minimising the side is a linear program (SciPy HiGHS, feasibility tolerance 1e-10, pair margin 1e-9). Any solution is a valid packing, because every pair keeps a separating axis. The axes are re-chosen at the new positions and the LP solved again until the side stops falling. Then squares tilted alike (0.5 degree bins) are turned together by +/- 2e-3, 5e-4, 1e-4 and 2e-5 radians, and finally tilted squares one at a time; each change is kept only if the LP side drops. Results are checked by the exact validator before saving. Since V2.19.5, `--deltas` sets the angle turns tried (radians, largest first, default 2e-3,5e-4,1e-4,2e-5), `--bin-deg` the angle-class bin size (default 0.5), `--trust` how far a square may move in one LP step (default 0.25), and `--single-upright` also turns the upright squares within 1.6 of a tilted square one at a time.

  Tuning test (V2.19.5): 16 puzzles, n = 590-605, from the same unpolished portfolio, 1 minute each on 4 workers. Total score gain: defaults 5.009e-6 (6 puzzles improved, 0 invalid); `--deltas 1e-2,2e-3,5e-4,1e-4,2e-5` 4.810e-6 (5, 1 invalid); `--bin-deg 0.1` 4.790e-6 (6, 1 invalid); `--bin-deg 2.0` 5.144e-6 (7, 0); `--trust 0.5` 4.950e-6 (6, 0); `--single-upright` 5.009e-6 (6, 0); defaults at 3 minutes 5.045e-6 (6, 1 invalid). The spread is within a few percent, so the defaults stay. More time per puzzle did not help either: the polish converges within about a minute, so `--minutes 1` is enough for a full pass. `--margin` sets the pair margin (default 1e-9). Below that the solver's feasibility tolerance (1e-10) leaves tiny overlaps: at 2e-10 on n = 590-620, 5 results were rejected and 10 puzzles improved, against none rejected and 15 improved at 1e-9, for a saving of about 1e-9 of score per puzzle. Targets: `--n`, `--top-gaps K`, `--seeds K` or `--all`. On saved record-family packings it mostly recovers the import spacing (about 2.5e-10 on n=335) and nothing more: those packings are already optimal for their angles. The idea of tying angles into classes and releasing them comes from the chaydavs/squares-in-squares research notes (see External data).
* V2.19 research note, exact L-frames. Following McClenagan (2026) and Bui (2025), a strip of width j + d (d the fractional part of the side) holds stacks of j + 1 squares when they are tilted by the angle t with (j + 1) cos t + sin t = j + d, so each stack touches both sides of the strip. An exact L frame (a bottom strip across the full width, a left strip above it, an upright block of whole-number width and height, upright end caps stepped into the strip ends) was built and checked for every non-square n from 50 to 1000. It beats the plain grid by 9-15 squares at n = 592-861, but holds 5-8 squares fewer than the saved packings at those sides, and beat the saved packing for no n at all. The leaders' large-n layouts must treat the strip ends with the staircases those papers describe; that construction is not in SquarePak.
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
| V2.16.1 | `import-yaml` reads BuddenPing/PingYou file names | — |
| V2.17 | `search-band`: new layouts from straight, double and V-shaped band blueprints | — |
| V2.18 | `search-band` shapes corner, herringbone, patch, composition and redesign; adaptive margins capped below the next whole number; best side by shape | — |
| V2.18.1 | Fix: `report` failed with UnboundLocalError (`write_report` was re-imported inside another command) | — |
| V2.19 | `polish-angles` (exact fixed-angle LP, angle classes); LP finish and `--lp-seconds` in `search-band`; opt-in `stacks` and `lframe` shapes; end-cap pass | — |
| V2.19.1 | `polish-angles` survives a dying worker (restarts the workers, retries the puzzles that were running one at a time, skips any that crash twice); `--n` accepts ranges such as 330-1000; progress counter; 60 s limit per LP | — |
| V2.19.2 | `import-csv` rebuilt: dry run unless `--apply`, one file or a folder of submission CSVs, best per n across files, a bad puzzle is rejected instead of stopping the import, 1e-9 import spacing like the other importers, per-puzzle report | — |
| V2.19.3 | `import-npz` for the Living Atlas per-puzzle `.npz` files | — |
| V2.19.4 | `polish-angles --margin`: the minimum gap the LP keeps between squares (default 1e-9). Tested at 2e-10 on n = 590-620: 5 results failed the exact check and 10 puzzles improved, against 0 and 15 at 1e-9 | — |
| V2.19.5 | `polish-angles --deltas`, `--bin-deg`, `--trust`, `--single-upright`; tuning test recorded (defaults unchanged) | — |
| V2.19.6 | `polish-angles --hang-limit`: a puzzle still running after 2 x `--minutes` + 2 minutes (by default) is stopped and skipped; the puzzles running beside it go again; the final line lists every skipped puzzle | — |
| V2.20 | `search-insert`: adds one square at a time to the best packing of each band at a side just under the grid, skipping sides the Karakus bound rules out; GPU or CPU Adam relax, float64 proof, exact check, squeeze; `--watch` shows the new square being worked in; `--list` prints each band's frontier. Also fixed: the V2.19.4-V2.19.6 history rows had been put in the commands table | — |

Notes:

* The V2.9 gap between local (23.302) and Kaggle (23.337) came from puzzles Kaggle's interval check could not certify. Kaggle scores those as the plain grid. `certify` (V2.9.1) finds them before upload.
* V2.8's `search-global` builds only axis-parallel layouts, which can never beat the grid. It is kept for compatibility.

## External data

* **Ellsworth catalog** (V2.10): https://kingbird.myphotos.cc/packing/squares.html. It is public and free to all participants, which competition rule B.6 permits. Each SVG credits the packing's discoverers. Keep the SVG folder with the project as the record of where those packings came from.
* **Couzo square-packing records** (V2.12, `import-txt`): https://github.com/franciscouzo/square-packing. Record packings credited to Francisco Couzo, as `n<N>.txt` files (`# n`, `# s`, then `x y theta` per square, theta in radians). The repository also holds a bound catalogue for n up to 10000 and certificate files. Its README says counts above 324 are not published while the Kaggle competition runs. The repository states no license, so record its URL as the source.
  * `certificates/best/` (V2.13, `import-cert`): 1089 exact rational witnesses covering n=1–10000 (720 with n ≤ 1000). Each `n<N>.cert` has a header `n side` and rows `x y t` with t = tan(θ/2). The catalogue's `manifest.json` and `README.md` give the source, construction and certificate credits for each packing. Many witnesses come from other authors (for example Kearney and Shiu, PingYou Ltd), so cite the manifest rather than Couzo alone. Keep `best/` (with `SHA256SUMS`) alongside the project as the record of where they came from.
* **jlevy/squares witnesses** (V2.14, `import-yaml`): https://github.com/jlevy/squares, folder `packing/witnesses/known-best/`. Best-known packings for n = 1–324 in the `packing.squares:Witness/v2` YAML format, each citing its source in the file. The Squares Project website (https://squaremath.org/) credits each result. Rational and decimal witnesses are supported; algebraic-number witnesses are reported as failed.
* **BuddenPing / PingYou Ltd certificates** (V2.16.1, `import-yaml`): https://github.com/BuddenPing/square-packing-certificates. Exact rational witnesses for n = 105, 146, 153, 207, 261, 272 and 302, as `pingyou-nNNN-rational.yaml` (Witness/v2) plus `nNNN.cert.json`. The repository README credits PingYou Ltd for the refinements and constructions, and names the earlier authors each one builds on (Ryan Xu, Robert Barnett, Francisco Couzo, Evan Daniel, Nate Chaoweeraprasit / SQUISH). Several are pending review by the Squares Project maintainers. The `patch` shape in `search-band` (V2.18) follows the patch-and-bank construction described in the n=302 certificate. Keep the folder with its `SHA256SUMS` alongside the project as the record of where they came from.
* **dostashev/square-packing** (V2.17, method only): https://github.com/dostashev/square-packing, MIT license. Record packings with exact certificates for n = 155, 156, 175, 211, 232 and 264 (`records/nNNNN.sqpk`, `.sqcert`). These were not imported: the portfolio already matches or beats all six. `search-band` adapts its construction methods: a V-shaped band of tilted squares at a chosen angle with the rest filled by axis-aligned corner blocks (V2.17), and compositions of rectangles in opposite corners (V2.18). Credit for those approaches belongs to the repository's author.
* **Large-square packing literature** (V2.19, methods only): R. McClenagan, "Optimally Packing a Large Square by Unit Squares", arXiv:2602.01484 (2026); H. D. Bui, "Square packing with O(x^0.6) wasted area", arXiv:2508.04603 (2025); F. Chung and R. Graham, "Efficient packings of unit squares in a large square", Discrete & Computational Geometry 64 (2020); P. Erdős and R. L. Graham, "On packing squares with equal squares", J. Combin. Theory A 19 (1975). Source of the touching-stack strips tested in V2.19.
* **chaydavs/squares-in-squares RESEARCH.md** (V2.19, ideas only): https://github.com/chaydavs/squares-in-squares/blob/main/RESEARCH.md. Another competitor's notes on how large-n record packings are built (L frames of leaning stacks tilted about 5-10 degrees for boxes of about 24 and up; wide bands near 20 degrees for boxes near 17) and on fixed-angle LP with angle classes. Not verified; no data taken from it.
* **Living Atlas of Tight Packings** (malyshevdanil, Kaggle, Apache 2.0) (V2.19.3, `import-npz`, if you choose to use it): a public Kaggle notebook that merges about 50 public notebooks' packings and credits each of them; per-puzzle `nNNN.npz` files and a `submission.csv`. These are other competitors' packings: check the competition rules before submitting them, and credit the notebook and the authors it credits.
* **Best-known reference** (V2.15, `squarepak/data/best_known.json`): best-known side for n = 1–1000, compiled from the sources above and the Kaggle leaderboard comparison. It is used only to choose `--top-gaps` targets and contains no coordinates.
* **Official metric** (`metric/kaggle_metric.py`): from https://www.kaggle.com/code/metric/squares-in-squares.
