# SquarePak V1.1 — Windows / PyCharm / TensorFlow 2.10
# Copyright (C) Christian A. Kenyeres. All rights reserved.

Upgrade from V1.0: retains `squarepak` package and existing JSON portfolio layout. No need to migrate `outputs/portfolio`.

## Environment

Use existing Conda `tf210-py310` environment (Python 3.10, Windows native, NVIDIA RTX 3090). **Do not replace TensorFlow or install PyTorch.**

```bat
conda activate tf210-py310
cd /d E:\PycharmProjects\SquarePak
python -m pip install -e ".[dev]"
python -m pytest -q
python -m squarepak doctor
```

### Upgrade procedure

1. Back up your existing `SquarePak` directory, especially `outputs/portfolio`.
2. Extract this ZIP to a temporary directory.
3. Copy the updated `squarepak`, `tests`, `pyproject.toml`, and `README.md` into your existing project. **Do not overwrite `outputs/portfolio`.**
4. Run the commands above.

## Commands

```bat
python -m squarepak baseline --max-n 20
python -m squarepak score --max-n 20
python -m squarepak refine-lp --n 10
python -m squarepak import-csv --input E:\path\to\known_good_submission.csv
python -m squarepak export --output outputs\submissions\submission.csv
python -m squarepak audit --input outputs\submissions\submission.csv
python -m squarepak export --all --output outputs\submissions\full.csv
```

### Scoring

Kaggle scores each puzzle by `L / sqrt(n) - 1`, where `L` is the axis-aligned side length of the bounding square. Missing puzzles are charged the grid score. Local score uses float64; it is **not** the official mpmath/interval arithmetic metric.

### CSV

Column order: `id,n,square_id,x,y,angle` with radians, centers, sequential IDs. Default export includes only improved puzzles (to reduce size); `--all` includes all portfolio puzzles. Export applies a tiny positive coordinate expansion around origin to reduce near-contact precision issues and reloads/audits its own CSV.

**Before submitting:** run the Kaggle [official metric](https://www.kaggle.com/code/metric/squares-in-squares/output) against the CSV, ideally preserving decimal strings. Local SAT is a fast screening check, not a proof of acceptance by the official high-precision validator.

### Importer

`import-csv` accepts existing Kaggle-schema CSV files and validates each puzzle. It does not yet parse certificate repositories, SVGs, or arbitrary public JSON schemas. Check licenses and provenance before importing outside solutions.

### LP refinement

`refine-lp` uses SciPy HiGHS to optimize translations and enclosing side with fixed square rotations and fixed pairwise separation axes. It is a real linear program, but **not yet full SLP with rotation linearization**. Current limit n <= 150; improvement is not guaranteed.

### GPU

`doctor` detects TensorFlow GPUs, but optimization is currently CPU-only. TensorFlow 2.10 GPU kernels are planned for V1.2. The same code layout can later run on RunPod with an updated environment.

### Known limitations

- No bundled official Kaggle metric, no verified leaderboard submission yet.
- Local double precision collision checks can disagree with interval arithmetic at exact contacts.
- Public packing importer currently supports only CSV, not certificates/SVGs.
- LP uses fixed rotations, so some strong packings cannot improve.
- Full 1,000-puzzle CSV validation may take time due to pairwise collision checks.
