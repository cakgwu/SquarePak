# SquarePak V2.11 — L-extension of record packings

New command: `search-extend`. It is a dry run unless you add `--apply`, and only saves strict, exactly validated improvements.

## Idea

Take a packing P of n0 squares with a non-integer side s0 (for example the n = 10 record, 3.707). Put it in the corner of a box of side S = s0 + m and fill the L-shaped border with ordinary grid squares:

* right strip, beside P: m columns × floor(s0) rows
* top strip, full width: floor(s0 + m) columns × m rows

That gives n = n0 + m·floor(s0) + m·floor(s0 + m) squares in side s0 + m. P's fractional advantage carries over to large n: n0 = 10, m = 20 gives 530 squares in 23.707 instead of 24.

The older `propagation.extend` first rounds the frame up to the next integer side, which throws that advantage away. Extended packings become seeds for further rounds (`--rounds`, default 3). Strip squares have a 1e-9 gap from P, so all contacts are certifiable.

## Commands (Windows)

```bat
python -m squarepak search-extend
python -m squarepak search-extend --apply
python -m squarepak export --all --output outputs\submissions\submission.csv
python -m squarepak certify --metric metric\kaggle_metric.py --input outputs\submissions\submission.csv --workers 15 --fix --output outputs\submissions\submission_certified.csv
```

It runs in seconds. Use `--verbose` to print every improved n.

## Measured on the construction + catalog test portfolio

207 puzzles improved, 24.097 → 23.166 (gain 0.931), almost all for n > 310. The emulated Kaggle check accepts all of them: 0 rejected, and its total matches local. Your portfolio is already better than the test portfolio for many large n, so the dry run will show your real gain.
