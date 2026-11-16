# SquarePak V2.4.2 — Diagnostic SLP

This is a **source-only update** based on the `squarepak.zip` provided by the user. It does **not** contain the user's saved `outputs/portfolio` or Kaggle submissions. Back those up before installing.

## Changes
- Adds `--diagnostics` to `search-slp`, printing the linear program's requested side reduction, maximum translation and rotation, contact-pair count, trust-region radius, and exact rejection reasons.
- Writes the full per-puzzle diagnostics into an additional `diagnostics` column in the report CSV, even without `--diagnostics`.
- Fixes the status comparison so `stationary (LP dL=..., pairs=...)` terminates promptly instead of being treated as a recoverable failure.
- Keeps strict SAT geometry validation and save-only-if-improved semantics.
- Adds a controlled synthetic regression test showing that a deliberately loose 2-square layout is actually reduced.

## Windows commands

Dry-run first:

```bat
python -u -m squarepak search-slp --start-n 10 --end-n 50 --iterations 8 --trust 0.04 --angle-trust 0.01 --diagnostics --output outputs\reports\v242_diagnostic.csv
```

Test one known rejection:

```bat
python -u -m squarepak search-slp --start-n 11 --end-n 11 --iterations 8 --trust 0.04 --angle-trust 0.01 --diagnostics --output outputs\reports\v242_n11.csv
```

Only use `--apply` if validated improvements appear. The optimizer is CPU-based.

## Important limitations

This is **not** a guarantee of better competition scores. The current LP still fixes a separation direction for each nearby pair and uses a first-order rotation approximation. A locally jammed packing can legitimately be stationary; a rotated candidate can be rejected by the exact SAT validator. The diagnostic output makes these cases visible, but this version does not implement a general contact-topology-changing search or an advanced nonlinear local optimizer.

The code is based on the uploaded `squarepak.zip`, rather than an unseen full project tree. Preserve your existing project files, portfolio, reports, and submissions.
