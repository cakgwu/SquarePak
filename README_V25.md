# SquarePak V2.5 — Contact-aware nonlinear search

Independent square coordinates only; no competitor submissions. V2.5 adds `search-contact` and retains all previous commands. CPU SciPy SLSQP, not TensorFlow/GPU. A validated portfolio is required for meaningful results.

## Install
Back up `outputs/portfolio` and your submission CSV. Overlay the extracted `squarepak` folder onto the existing project; do not delete `outputs`.

## Dry run (recommended)

```bat
python -u -m squarepak search-contact --start-n 10 --end-n 30 --groups 12 --group-size 8 --restarts 2 --trust 0.12 --diagnostics --output outputs\reports\v25_dry.csv
```

## Apply only strict SAT-validated improvements

```bat
python -u -m squarepak search-contact --start-n 10 --end-n 30 --groups 12 --group-size 8 --restarts 2 --trust 0.12 --apply --output outputs\reports\v25_apply.csv
```

Extend to n=31..100 if small-range trials find useful improvements. n>200 may be slow due to contact graph construction and nonlinear solves. `--no-rotation` restricts movement to translations. `--seed` gives reproducible restart choices. `--maxiter` controls SLSQP effort. Each puzzle prints progress and ETA and writes a CSV with diagnostics.

## Important limitations

The nonlinear solver holds the existing lower-left enclosing-frame origin fixed and optimizes local clusters. Collision constraints use the currently selected separating axes; exact SAT validates every candidate before it is accepted. Local contact-topology changes are limited and improvements are not guaranteed. The optimizer can report `no improvement` even on valid packings. A zero-improvement run should not be repeated at larger n without evidence of benefit. The score printed is local estimated, not Kaggle official.

## Verify

```bat
python -m pytest -q
python -m squarepak score --max-n 1000
python -m squarepak export --all --output outputs\submissions\submission_v25.csv
python -m squarepak audit --input outputs\submissions\submission_v25.csv
```
