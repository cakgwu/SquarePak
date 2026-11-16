# SquarePak V2.7 — Destroy-and-repair beam search

**Research goal:** official Kaggle score below **19.0**. This release does not claim to have reached that goal. Last user-reported local estimate: **23.333594067**; required reduction to go below 19 is more than **4.333594067** points.

## Installation (Windows)

Back up `outputs/portfolio` and your submissions first. Extract this ZIP and copy the project files into `E:\PycharmProjects\SquarePak`. The archive does not include your actual portfolio. Run in the `tf210-py310` Conda environment.

## First diagnostic run (dry run; does not save)

```bat
python -u -m squarepak search-beam --start-n 10 --end-n 30 --groups 12 --remove-count 3 --beam-width 8 --candidates 60 --diagnostics --output outputs\reports\v27_dry.csv
```

To explore more alternatives (slower):

```bat
python -u -m squarepak search-beam --start-n 10 --end-n 30 --groups 20 --remove-count 4 --beam-width 16 --candidates 100 --rotations --diagnostics --output outputs\reports\v27_wide.csv
```

Optional `--polish` runs the V2.6 nonlinear refinement only after a reconstruction has produced an improvement. Use `--apply` only after reviewing dry-run results. `--seed` controls reproducibility. The `search-repair` command from earlier releases is retained; **V2.7's command is `search-beam`**.

## Method

- Select contact-graph neighborhoods, remove 1–N squares, and keep the others fixed.
- Generate alternative placement centers from existing edge/corner coordinate combinations, with optional rotation candidates.
- Build multiple partial arrangements in two insertion orders; prune arrangements whose current bounding side cannot beat the incumbent.
- Maintain collision-free states using SAT, retain a beam of geometrically distinct states, and validate full candidates with exact SAT before accepting.
- Optionally polish accepted candidates with the V2.6 feasibility-first optimizer.
- No competitor coordinate imports; starts come from the user's own portfolio.

## Limitations

This is an exploratory topology-changing search, not a guarantee of improvement. Keeping nonremoved squares fixed can block any gain in tightly packed instances. Beam width and candidate sampling can miss useful reconstructions. Large puzzles require targeted neighborhoods or broader construction methods. Score displayed after dry runs remains the saved portfolio score; projected gains are printed separately. This release is CPU-based; it does not use the RTX GPU.

## Validation

Run `python -m pytest -q` from the project directory. Tests include loose-layout reconstruction, dense-grid safety, and deterministic seeding.
