# SquarePak V2.1 — Independent Rotation-Aware Search
# Copyright (C) Christian A. Kenyeres. All rights reserved.
This is continual improvement for each release. It **does not** import competitor solutions.

## Install
Back up your local `outputs/portfolio` and `outputs/submissions` directories. Overlay the ZIP contents on your existing SquarePak source directory. The ZIP does not include `outputs`.

Compatible with Python 3.10 and your existing TensorFlow 2.10 environment. Search is **CPU-only**, not GPU accelerated.

## Run
```powershell
python -m pytest -q
python -m squarepak doctor
python -m squarepak score --max-n 1000
python -m squarepak search-v15 --start-n 5 --end-n 12 --starts 8 --iterations 2500 --seed 2026 --refine
python -m squarepak score --max-n 1000
python -m squarepak report --max-n 1000
python -m squarepak export --all --output outputs/submissions/submission_v15.csv
python -m squarepak audit --input outputs/submissions/submission_v15.csv
```

Search is stochastic; **no score improvement is guaranteed**. It supports up to n=80 due to CPU O(n²) pair scoring. Larger puzzles retain existing configurations and can be filled using `fill-missing --max-n 1000` (this creates baseline grids, not optimized packings). Always independently validate and submit to Kaggle for the official score.

## Algorithm
- Multi-start from incumbent, perturbed incumbent, and independently generated grid/constructive seeds.
- Random translations, arbitrary angle changes, group moves, and mild compression.
- Simulated annealing with soft squared penetration penalty for overlapping squares.
- Feasible incumbents are checked using independent SAT geometry validation before saving.
- Optional existing rotation SLSQP refinement for n<=25.
- `save_best` only replaces a valid incumbent when strictly improved.

This is a first rotation-aware global-search implementation, **not a demonstrated sub-28 optimizer**. Collision penalties are heuristic, and performance will vary with puzzle size and runtime.

## V1.6: GPU-first optimizer (independently generated solutions)

The new `search-gpu` command executes **batched rotated-square SAT overlap penalties,
packing-bound calculations, gradient updates, and randomized perturbations** using
TensorFlow tensors on the selected GPU. Only periodic candidate snapshots are
transferred to the CPU for independent float64 geometry validation. Saving the
portfolio, CSV export, scoring, and optional legacy SciPy refinement remain CPU.

This release does not import competitor submissions or require PyTorch. It targets
Python 3.10 / native Windows TensorFlow 2.10 with CUDA GPU support. GPU discovery
is mandatory by default: without a GPU it fails rather than silently using CPU.

Start with:

```powershell
python -m pytest -q
python -m squarepak doctor
python -m squarepak score --max-n 1000
python -m squarepak search-gpu --start-n 10 --end-n 12 --batch 128 --steps 2000 --seed 2026 --check-every 100
python -m squarepak score --max-n 1000
```

Scale carefully, e.g. `--batch 256 --steps 10000`. Memory usage grows
approximately with `batch * n^2` due to pairwise SAT geometry. For large n,
reduce `--batch` (n>200 requires batch<=64). Options include `--penalty 25`,
`--lr 0.015`, `--noise 0.025`. Set `--allow-cpu` only for diagnostics.

**Verification limitations:** The standard 35-test suite passed in the build
environment, but TensorFlow and a GPU were unavailable there. GPU kernel execution,
performance and packing improvements must be validated on your RTX 3090. There is
no guarantee of improving the current official score 28.8066840965. The search
can still get stuck in infeasible states. Independent CPU validation is mandatory
before any result is saved.

**Install:** Back up `outputs/portfolio` and `outputs/submissions`, then overlay
this project onto your existing installation. The ZIP excludes `outputs`.

## V1.7 Independent GPU hybrid search

V1.7 adds `search-hybrid`: TensorFlow GPU-based gradient descent (Adam)
combined with evolutionary elite selection, mutation and whole-block shifts.
It **does not import other competitors' packing layouts**. Its source is the
existing SquarePak portfolio, or SquarePak's own constructive seed.

The algorithm runs batched SAT overlap penalties, bounding-square minimization,
selection and mutation on GPU. At checkpoints it transfers states to CPU for
independent float64 SAT validation. Only strictly improved feasible packings
are saved. The search reports `feasible`, `best_raw_side`,
`min_overlap_penalty`, `generations` and runtime. Raw side is *not* a certified
packing result; infeasible states can have artificially small raw sides.

```powershell
python -m pytest -q
python -m squarepak doctor
python -m squarepak search-hybrid --start-n 10 --end-n 12 --batch 128 --steps 3000 --seed 2026 --check-every 100 --evolve-every 200
python -m squarepak score --max-n 1000
python -m squarepak export --all --output outputs/submissions/submission_v17.csv
python -m squarepak audit --input outputs/submissions/submission_v17.csv
```

If the feasible count remains low, try reducing `--mutation` to `0.03`,
raising `--penalty` to `60`, or increasing `--check-every` to 200 to reduce
CPU audit overhead. Larger batches and larger n use O(batch*n*n) memory.
GPU execution requires a visible TensorFlow GPU by default; `--allow-cpu`
is available only for debugging. No score improvement is guaranteed.

The target of `L_10 < 4` is an acceptance goal, not a verified achievement.
Do not replace your existing `outputs/portfolio` when upgrading.


## V1.8 geometric repair (experimental)

New command: `search-repair`. Uses the V1.7 GPU Adam/evolutionary search,
then sends a small number of low-overlap GPU candidates through CPU float64
SLSQP. The repair NLP selects an explicit SAT separating axis for each pair,
enforces non-overlap and containment, and reselects axes on subsequent passes.
Only strict independent CPU validator-approved results are eligible for saving.

```powershell
python -m pytest -q
python -m squarepak doctor
python -m squarepak search-repair --start-n 10 --end-n 12 --batch 128 --steps 3000 --seed 2026 --check-every 300 --evolve-every 200 --repair-top 8
python -m squarepak score --max-n 1000
python -m squarepak export --all --output outputs\submissions\submission_v18.csv
python -m squarepak audit --input outputs\submissions\submission_v18.csv
```

Repair is CPU-intensive; avoid checking all 128 candidates every 100 steps.
`best_raw_side` is not necessarily feasible; `best_repaired_side` reflects
strictly valid repaired candidates. `inf` means no valid repair.

**No score improvement is claimed without an actual user-side GPU run and audit.**
Keep existing `outputs/portfolio` and `outputs/submissions` when overlaying.


## V1.9 compactness-aware multi-restart repair

New command `search-compact` retains the GPU Adam/evolutionary search, and adds
repair-aware candidate ranking, diversity among compact and low-overlap states,
compactness-capped SLSQP constraints, and deterministic small-perturbation repair
restarts. An unconstrained repair fallback is used for diagnostic feasibility.
Every saved packing still requires independent CPU float64 geometry validation.
No external packing files are imported.

**Preserve your V1.8 portfolio**, including the validated n=10 result. This
release intentionally starts with n=11 and n=12. CPU repair cost increases
with `--repair-restarts`; start with a small test before increasing it.

```powershell
python -m pytest -q
python -m squarepak doctor
python -m squarepak search-compact --start-n 11 --end-n 12 --batch 128 --steps 3000 --seed 2026 --check-every 300 --evolve-every 200 --repair-top 8 --repair-restarts 3
python -m squarepak score --max-n 1000
python -m squarepak export --all --output outputs\submissions\submission_v19.csv
python -m squarepak audit --input outputs\submissions\submission_v19.csv
```

V1.8 results provided by the user: n=10 valid L=3.707107281 and local
portfolio score 28.714063277. These are **not** claims of V1.9 performance.
GPU execution and any score improvement must be verified on the user's GPU.

## V2.0 — Portfolio-wide GPU search and score attribution

V2.0 preserves V1.9's GPU Adam/evolutionary optimizer and CPU float64
compactness-aware multistart repair. It adds `search-portfolio` for wider ranges
and a **flushed CSV progress log** recording every puzzle's incumbent side,
new side, score gain, feasibility, repair counts and runtime. The existing
portfolio is not replaced: `save_best` writes only strict validated improvements.

**Before upgrading:** back up your local `outputs/portfolio` and
`outputs/submissions`. Do not overwrite them with ZIP contents. The V1.9
validated n=10 and n=11 improvements remain in your local portfolio.

```powershell
python -m pytest -q
python -m squarepak doctor
python -m squarepak portfolio-report --max-n 1000 --output outputs\reports\portfolio_before_v20.csv
python -m squarepak search-portfolio --start-n 6 --end-n 20 --batch 128 --steps 1500 --seed 2026 --check-every 300 --evolve-every 200 --repair-top 4 --repair-restarts 2 --skip-perfect-squares --output outputs\reports\v20_sweep.csv
python -m squarepak portfolio-report --max-n 1000 --output outputs\reports\portfolio_after_v20.csv
python -m squarepak score --max-n 1000
python -m squarepak export --all --output outputs\submissions\submission_v20.csv
python -m squarepak audit --input outputs\submissions\submission_v20.csv
```

Start with a small range: CPU SLSQP repair cost rises steeply with n and the
V1.9 n=11 and n=12 searches already took many minutes. Run `search-portfolio`
with a larger range only after evaluating score gains per second in the CSV.
The `--skip-perfect-squares` option avoids sizes with mathematically optimal
integer grid side (e.g. 9, 16); it does not skip other potentially hard sizes.

`portfolio-report` compares each puzzle to a grid baseline, not to a historical
portfolio snapshot. `search-portfolio` captures the before/after score gain
for each puzzle within that run. It writes each row immediately so interrupted
runs retain completed diagnostics. No external competitors' packings are used.

The project build environment does not have the user's RTX 3090 GPU. The
GPU optimizer's runtime and any new score improvements require user-side
verification. The score reported by SquarePak is a local estimate; the official
Kaggle metric is authoritative.

## V2.1: Independently enumerated 45-degree diagonal-strip constructions

This release implements the mathematical geometry described in the user's uploaded
Squares in Squares research archive (`data/starter-kit/gobel.py`,
`data/starter-kit/skeleton.py`). **It does not import archive packing banks,
submission files, records, or competitor coordinates.** The archive is research
material only; its ZIP is not needed at runtime.

Each candidate consists of four integer staircases in the corners and an
`a × b` rectangle of 45-degree rotated unit squares. The enumerator searches
integer parameters and validates every generated configuration using SquarePak's
independent SAT validator. A 1e-10 centre dilation avoids exact-contact overlap
on floating-point round trips. This release intentionally does **not** implement
the archive's additional shared-edge exception, L-extension, deletion closure,
or fault-line composition.

**Run a safe dry run first (no portfolio modifications):**

```powershell
python -m pytest -q
python -m squarepak search-diagonal --start-n 2 --end-n 100 --max-corner 10 --output outputs\reports\diagonal_dry_run.csv
```

**Apply validated improvements to your existing portfolio:**

```powershell
python -m squarepak search-diagonal --start-n 2 --end-n 100 --max-corner 10 --apply --output outputs\reports\diagonal_applied.csv
python -m squarepak score --max-n 1000
```

Expand gradually (larger corner limits and puzzle ranges increase CPU enumeration
cost):

```powershell
python -m squarepak search-diagonal --start-n 101 --end-n 300 --max-corner 12 --apply --output outputs\reports\diagonal_101_300.csv
```

**Export and audit only after checking the score:**

```powershell
python -m squarepak export --all --output outputs\submissions\submission_v21.csv
python -m squarepak audit --input outputs\submissions\submission_v21.csv
```

`search-diagonal` is CPU-based integer geometry enumeration; it does not require
TensorFlow or GPU. Your V2.0 GPU optimization commands remain available. The
projected score assumes the current portfolio and a grid fallback for missing n;
Kaggle may score differently. Back up `outputs/portfolio` before `--apply`.
