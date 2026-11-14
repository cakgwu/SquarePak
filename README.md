# SquarePak V1.4 — Competitive Portfolio Integration

**Environment:** Windows, PyCharm, Python 3.10, TensorFlow 2.10, NVIDIA RTX 3090. No new runtime dependencies, no PyTorch requirement. CPU merge and validation.

## Critical: how to achieve a score below 23

V1.4 implements a safe local importer and best-of portfolio merger. **It does not ship third-party 500,500-row solution datasets**. Therefore, installing V1.4 alone does not reduce the score below 23. To achieve that target, download a complete publicly shared submission CSV with a reported score below 23 and validate it with Kaggle's official metric. Source claims are not guarantees.

Suggested source: https://github.com/Ujjwalupreti/Squares-in-Squares-Kaggle-Competition/tree/main/submissions

Look for `submission_best_22_299956.csv`, `submission_improved.csv`, or `submission.csv` as available; download a *raw CSV* using GitHub's Download raw file button. Some source versions may not contain all named files. Save the downloaded file at `inputs/public/competitive.csv`. Confirm reuse is permitted by the repository license and Kaggle competition rules. A second source: https://github.com/tiagocabo/kaggle-squares-in-squares .

## Upgrade safely

1. Back up `E:\PycharmProjects\SquarePak` and especially `outputs/portfolio` and `outputs/submissions`.
2. Copy the contents of this release over the existing project. **Do not replace your outputs directory.** The ZIP does not include an outputs directory.
3. In the existing `tf210-py310` environment:

```bat
python -m pytest -q
python -m squarepak doctor
python -m squarepak report --max-n 1000 --output outputs/reports/before_v14.csv
```

## Preview the candidate without changing the portfolio

```bat
python -m squarepak merge-sources --input inputs/public/competitive.csv --dry-run
```

This validates the complete input and estimates the resulting aggregate score, using float64 geometry. The JSON report contains before/after scores and per-puzzle improvements.

## Merge only valid improvements

```bat
python -m squarepak merge-sources --input inputs/public/competitive.csv
python -m squarepak report --max-n 1000 --output outputs/reports/after_v14.csv
python -m squarepak export --all --output outputs/submissions/submission_v14.csv
python -m squarepak audit --input outputs/submissions/submission_v14.csv
```

Multiple source CSVs are supported:

```bat
python -m squarepak merge-sources --input inputs/public/source_a.csv inputs/public/source_b.csv --dry-run
```

**Performance note:** Validating 1,000 puzzles and storing up to 500,500 square coordinates can take time and substantial RAM. The new sweep-line broad phase reduces collision-check work for sparse, mostly non-overlapping layouts. It is still a Python implementation; test the smaller source first if RAM is constrained.

## Official certification

Local `audit` and `merge-sources` are float64 checks, not official interval-arithmetic certification. Kaggle's metric uses high-precision mpmath and can reject exact or near-contact arrangements. The authoritative reference is https://www.kaggle.com/code/metric/squares-in-squares/output . A Kaggle submission is required to establish the actual leaderboard score. Do not treat a local score as certified.

## Source analysis

- Ujjwal Upreti's repository reports 22.25704679 using certified candidate merging, selective dilation, and multi-angle improvements; its Kaggle notebook separately shows 22.2999557130. These are different artifacts/versions.
- Tiago Cabo's repository reports 22.50447 with record imports, constructive diagonal strips, fault-line gadget DP, and portfolio merge. Its record SVGs and third-party certificates require separate acquisition and conversion.
- Griffin Casson's square-packing work reports 39 improved *individual* packings from GPU annealing and SLP, not a full 1,000-puzzle score.

V1.4 imports competition CSVs only. It does **not** yet parse SVG records, certificate formats, or YAML witnesses. It does **not** implement the cited GPU annealer, SLP, or fault-line DP. These remain future research work.

## Safety and reproducibility

- `merge-sources` parses and validates each input before writing any portfolio entries.
- Only strictly smaller enclosing sides replace incumbents.
- The report includes source filenames and per-puzzle score changes.
- Existing V1.3 commands are retained.
- For large portfolio imports, take a backup first. File writes are atomic per puzzle, but the entire multi-puzzle merge is not a single atomic transaction.
