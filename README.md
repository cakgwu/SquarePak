# SquarePak V1.0
# Copyright (C) Christian A. Kenyeres. All rights reserved.

Local-first, reproducible unit-square packing project for Kaggle's **Squares in Squares** competition. Designed for **PyCharm + RTX 3090**, with future RunPod portability.

## Status and important caveats

- **Implemented:** grid baseline, rotated-square geometry, SAT overlap checks, normalized-side scoring, best-valid-solution JSON portfolio, basic CPU annealing experiment, plots, provisional CSV export, unit tests, CUDA device discovery.
- **Not implemented:** SLP, competitive public packing importer, CUDA optimization kernels, high-precision official evaluator, exact Kaggle submission adapter, automated RunPod deployment.
- **Important:** Kaggle's live submission schema and official scoring code have **not** been verified. The included `id,n,square_id,x,y,angle` CSV is explicitly **provisional**. Compare against the current sample submission and adapt before submitting. The score here is an *illustrative objective*, not a claim of official leaderboard equivalence.
- The annealer only accepts valid perturbations, which is intentionally conservative and generally weak for tightly packed configurations. It is a scaffolding experiment, not a competitive optimizer.

## Setup (Windows / PyCharm)

1. Install Python 3.12 and open this folder as a PyCharm project.
2. Select a fresh virtual environment for this project.
3. In PyCharm Terminal (PowerShell):

```powershell
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m pytest -q
python -m squarepak doctor
python -m squarepak baseline --max-n 1000
python -m squarepak score --max-n 1000
python -m squarepak plot --n 10
python -m squarepak optimize --n 10 --iterations 1000
python -m squarepak export
```

The 1..1000 baseline has 500,500 square records and may take time to generate and validate on a CPU. Start with `--max-n 20` while developing; scoring then needs the matching `--max-n 20`. For performance, validation of dense 1000-square layouts is currently quadratic, so avoid repeatedly regenerating all solutions during early tests.

## GPU setup

Install a **CUDA-compatible PyTorch build** using the current command from https://pytorch.org/get-started/locally/ (do not assume a generic pip installation enables CUDA). Run `python -m squarepak doctor` to confirm the RTX 3090 is visible. **V1.0 does not yet execute packing optimization on the GPU.** `config/local.yaml` reserves a backend setting for future CUDA kernels.

## Design notes

- Each unit square is represented by its **center** `(x,y)` and a rotation `angle` in **radians**.
- The geometry module calculates an enclosing axis-aligned square and checks pairwise overlap. Edge touching is allowed.
- Validation uses standard floating-point tolerances. An official high-precision metric remains necessary for competitive submissions.
- `save_best` normalizes translations and saves only strictly better **valid** packings.
- The portfolio is stored as one JSON file per `n`, so a long optimization job can be resumed without overwriting stronger solutions.
- Generated files go under `outputs/` and are excluded from Git.

## Roadmap

1. Download official Kaggle sample submission and evaluator, replace provisional submission/scoring adapters, add official-equivalence tests.
2. Add curated importers for publicly licensed, competition-permitted packing configurations.
3. Profile and accelerate geometry checks using spatial indexing and/or Numba.
4. Implement SLP refinement and compare against known configurations.
5. Add multi-start SA, GPU-batched search, checkpointing, and experiments dashboard.
6. Create a portable RunPod Docker environment after local validation.

## Project layout

- `squarepak/geometry` — geometry and SAT
- `squarepak/validation` — independent checks
- `squarepak/packing` — grid generator
- `squarepak/optimizers` — experimental annealing
- `squarepak/portfolio` — best-solution persistence
- `squarepak/visualization` — plotting
- `squarepak/cli.py` — command-line interface
- `tests/` — pytest suite
- `config/local.yaml` — planned experiment settings (currently a reference config, not automatically loaded by CLI)
