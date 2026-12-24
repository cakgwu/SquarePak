"""Command-line interface: ``python -m squarepak <command> [options]``.

Every command and option is described in its --help text
(``python -m squarepak <command> --help``). The usual workflow:

1. import public packings (import-csv, import-svg, import-txt, import-cert, import-yaml,
   import-npz) and improve puzzles with the searches (search-ga, search-insert,
   search-inherit, search-splice, search-refill, search-band, search-basin,
   search-extend, polish-angles); all of these are dry runs unless --apply is given;
2. export writes the submission CSV from the portfolio;
3. certify checks it with Kaggle's official metric (strings and float64) and --fix
   repairs borderline contacts;
4. gate gives the final GREEN/RED verdict before you upload (it never submits).

Attributes:
    DEFAULT_PORTFOLIO (str): portfolio folder used when --portfolio is not given.
"""
import argparse
import csv
import math
import time
from pathlib import Path

from squarepak import pub
from squarepak.analysis import write_report
from squarepak.certify import run as run_certify
from squarepak.compute import device_info
from squarepak.extend_run import run as run_extend
from squarepak.gate import run as run_gate
from squarepak.geometry.core import enclosing_side
from squarepak.importers.csv_import import run_csv
from squarepak.importers.svg_import import run as run_import_svg
from squarepak.importers.txt_import import (
    run as run_import_txt,
    run_cert,
    run_npz,
    run_yaml,
)
from squarepak.interrupt import stop_on_ctrl_c
from squarepak.optimizers.anneal import anneal
from squarepak.optimizers.band_run import run as run_band
from squarepak.optimizers.basin import run as run_basin
from squarepak.optimizers.contact_v25 import refine_contact
from squarepak.optimizers.contact_v26 import refine_feasible
from squarepak.optimizers.destroy_repair_v27 import refine_repair
from squarepak.optimizers.discovery import discover
from squarepak.optimizers.ga import run as run_ga
from squarepak.optimizers.gpu_search import search_gpu
from squarepak.optimizers.hybrid_gpu import search_hybrid
from squarepak.optimizers.inherit import run as run_inherit
from squarepak.optimizers.insert import run as run_insert
from squarepak.optimizers.penalty_search import search as penalty_search
from squarepak.optimizers.polish_run import run as run_polish
from squarepak.optimizers.refill import run as run_refill
from squarepak.optimizers.rotation import refine_rotations
from squarepak.optimizers.slp import refine_translations
from squarepak.optimizers.slp_v24 import refine_slp
from squarepak.optimizers.soft import run as run_soft
from squarepak.optimizers.splice import run as run_splice
from squarepak.packing.composition import best_candidate
from squarepak.packing.constructive import constructive_seed
from squarepak.packing.diagonal import construct, enumerate_shapes
from squarepak.packing.global_v28 import search_global
from squarepak.packing.grid import grid
from squarepak.packing.propagation import proposals
from squarepak.portfolio.store import load_portfolio, save_best
from squarepak.scoring import contribution, grid_contribution, total_score
from squarepak.skiplist import DEFAULT_FILE as DEFAULT_SKIP_FILE, run_make_skip
from squarepak.spinner import Spinner
from squarepak.squeeze_run import run as run_squeeze
from squarepak.submission import audit_csv, export_csv
from squarepak.validation.checks import validate
from squarepak.visualization.gallery import run as run_gallery
from squarepak.visualization.plot import save_plot

DEFAULT_PORTFOLIO = "outputs/portfolio"


def _add_skip_args(p) -> None:
    """Give a command --skip-file and --no-skip (V2.28.5).

    Args:
        p (argparse.ArgumentParser): the command's parser.

    Returns:
        None.
    """
    p.add_argument("--skip-file", default=DEFAULT_SKIP_FILE,
                   help="puzzles to leave out, one per line or as ranges such as 72-78; make-skip writes it (default: %(default)s)")
    p.add_argument("--no-skip", action="store_true", help="ignore the skip file for this run")

def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser: one sub-command per tool, with its options and help texts.

    V2.28: separate from main() so that commands such as recombine and validate can run other
    commands (polish-angles, export, certify, gate) with exactly the options and defaults that
    typing them would give.

    Returns:
        argparse.ArgumentParser: the parser.
    """
    parser = argparse.ArgumentParser(prog="squarepak")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor",help="Show the compute devices: TensorFlow version and whether a GPU is visible")
    baseline = sub.add_parser("baseline",help="Save the plain grid packing for n = 1 ... --max-n (kept only where nothing better is stored)"); baseline.add_argument("--max-n",type=int,default=1000,help="last puzzle included (1 ... 1000) (default: %(default)s)"); baseline.add_argument("--portfolio",default=DEFAULT_PORTFOLIO,help="portfolio folder: one n_<NNNN>.json file per puzzle (default: %(default)s)")
    seed = sub.add_parser("seed-constructive",help="Save the constructive seed for one n (the 45-degree diamond for n = 5, else the grid)"); seed.add_argument("--n",type=int,default=5,help="puzzle to seed (default: %(default)s)"); seed.add_argument("--portfolio",default=DEFAULT_PORTFOLIO,help="portfolio folder: one n_<NNNN>.json file per puzzle (default: %(default)s)")
    score = sub.add_parser("score",help="Validate every stored packing and print the estimated score (missing n count as the grid)"); score.add_argument("--portfolio",default=DEFAULT_PORTFOLIO,help="portfolio folder: one n_<NNNN>.json file per puzzle (default: %(default)s)"); score.add_argument("--max-n",type=int,default=1000,help="last puzzle included (1 ... 1000) (default: %(default)s)")
    fill = sub.add_parser("fill-missing",help="Save a constructive seed for every n up to --max-n that the portfolio does not have yet"); fill.add_argument("--max-n",type=int,default=1000,help="last puzzle included (1 ... 1000) (default: %(default)s)"); fill.add_argument("--portfolio",default=DEFAULT_PORTFOLIO,help="portfolio folder: one n_<NNNN>.json file per puzzle (default: %(default)s)")
    optimize = sub.add_parser("optimize",help="Simulated annealing on one puzzle (CPU; mostly useful for small n); saves only an improvement"); optimize.add_argument("--n",type=int,required=True,help="puzzle to anneal"); optimize.add_argument("--iterations",type=int,default=3000,help="random moves tried (default: %(default)s)"); optimize.add_argument("--seed",type=int,default=42,help="random seed, for reproducible runs (default: %(default)s)"); optimize.add_argument("--portfolio",default=DEFAULT_PORTFOLIO,help="portfolio folder: one n_<NNNN>.json file per puzzle (default: %(default)s)")
    lp = sub.add_parser("refine-lp",help="Fixed-angle translation LP on one puzzle (n <= 150); saves only an improvement"); lp.add_argument("--n",type=int,required=True,help="puzzle to refine (n <= 150)"); lp.add_argument("--portfolio",default=DEFAULT_PORTFOLIO,help="portfolio folder: one n_<NNNN>.json file per puzzle (default: %(default)s)")
    rotate = sub.add_parser("refine-rotation",help="SLSQP refinement of positions and angles on one small puzzle (n <= 25); saves only an improvement"); rotate.add_argument("--n",type=int,required=True,help="puzzle to refine (n <= 25)"); rotate.add_argument("--maxiter",type=int,default=120,help="SLSQP iterations (default: %(default)s)"); rotate.add_argument("--portfolio",default=DEFAULT_PORTFOLIO,help="portfolio folder: one n_<NNNN>.json file per puzzle (default: %(default)s)")
    batch = sub.add_parser("refine-batch",help="Run refine-lp or refine-rotation over a range of puzzles"); batch.add_argument("--start-n",type=int,default=2,help="first puzzle of the range (default: %(default)s)"); batch.add_argument("--end-n",type=int,default=20,help="last puzzle of the range (default: %(default)s)"); batch.add_argument("--method",choices=["lp","rotation"],default="lp",help="lp: translation LP (n <= 150); rotation: SLSQP with angles (n <= 25) (default: %(default)s)"); batch.add_argument("--portfolio",default=DEFAULT_PORTFOLIO,help="portfolio folder: one n_<NNNN>.json file per puzzle (default: %(default)s)")
    report = sub.add_parser("report",help="Write a per-puzzle CSV report (side, score term, gain over the grid, source) and print the total"); report.add_argument("--max-n",type=int,default=1000,help="last puzzle included (1 ... 1000) (default: %(default)s)"); report.add_argument("--portfolio",default=DEFAULT_PORTFOLIO,help="portfolio folder: one n_<NNNN>.json file per puzzle (default: %(default)s)"); report.add_argument("--output",default="outputs/reports/portfolio.csv",help="file to write the results to (default: %(default)s)")
    importer = sub.add_parser("import-csv", help="Import competition-format submission CSVs (one file or a folder); dry run by default")
    importer.add_argument("--input",required=True,help="a submission .csv file, or a folder of them")
    importer.add_argument("--apply",action="store_true",help="save puzzles that beat the portfolio (without it: dry run)")
    importer.add_argument("--gap",type=float,default=1e-9,help="relative dilation applied on import, as for the other importers")
    importer.add_argument("--verbose",action="store_true",help="print every puzzle, including those that are rejected or do not improve")
    importer.add_argument("--portfolio",default=DEFAULT_PORTFOLIO,help="portfolio folder: one n_<NNNN>.json file per puzzle (default: %(default)s)")
    plot = sub.add_parser("plot",help="Draw one stored packing to an image file"); plot.add_argument("--n",type=int,required=True,help="puzzle to draw"); plot.add_argument("--portfolio",default=DEFAULT_PORTFOLIO,help="portfolio folder: one n_<NNNN>.json file per puzzle (default: %(default)s)"); plot.add_argument("--output",default="outputs/packing.png",help="image file to write (format from the extension) (default: %(default)s)")
    export = sub.add_parser("export",help="Write the Kaggle submission CSV from the portfolio (validated, dilated by --safety-gap, read back)"); export.add_argument("--portfolio",default=DEFAULT_PORTFOLIO,help="portfolio folder: one n_<NNNN>.json file per puzzle (default: %(default)s)"); export.add_argument("--output",default="outputs/submissions/submission.csv",help="submission CSV to write (default: %(default)s)"); export.add_argument("--all",action="store_true",help="export every stored puzzle; without it only puzzles better than the plain grid are written"); export.add_argument("--safety-gap",type=float,default=0.0,help="relative dilation of every puzzle before writing; 0 = none, since certify --fix dilates only the puzzles that need it, by the least that passes (default: %(default)s; before V2.28.6: 1e-10)")
    audit = sub.add_parser("audit",help="Local float64 check of a submission CSV (format and overlaps); not the official metric: use certify"); audit.add_argument("--input",required=True,help="submission CSV to check")
    discover_cmd = sub.add_parser("discover", help="Independent multi-start constructive search")
    discover_cmd.add_argument("--start-n", type=int, default=2,help="first puzzle of the range (default: %(default)s)")
    discover_cmd.add_argument("--end-n", type=int, default=20,help="last puzzle of the range (default: %(default)s)")
    discover_cmd.add_argument("--trials", type=int, default=100,help="random row arrangements tried per puzzle (default: %(default)s)")
    discover_cmd.add_argument("--seed", type=int, default=42,help="random seed, for reproducible runs (default: %(default)s)")
    discover_cmd.add_argument("--lp", action="store_true",help="refine the best arrangement with the translation LP (n <= 150)")
    discover_cmd.add_argument("--portfolio", default=DEFAULT_PORTFOLIO,help="portfolio folder: one n_<NNNN>.json file per puzzle (default: %(default)s)")
    explore = sub.add_parser("search-v15", help="Rotation-aware multi-start soft-collision search (CPU)")
    explore.add_argument("--start-n", type=int, default=5,help="first puzzle of the range (default: %(default)s)")
    explore.add_argument("--end-n", type=int, default=12,help="last puzzle of the range (default: %(default)s)")
    explore.add_argument("--starts", type=int, default=8,help="starts per puzzle (default: %(default)s)")
    explore.add_argument("--iterations", type=int, default=2500,help="moves per start (default: %(default)s)")
    explore.add_argument("--seed", type=int, default=2026,help="random seed, for reproducible runs (default: %(default)s)")
    explore.add_argument("--penalty", type=float, default=12.0,help="weight of the overlap penalty in the energy (default: %(default)s)")
    explore.add_argument("--refine", action="store_true",help="finish with SLSQP rotation refinement")
    explore.add_argument("--portfolio", default=DEFAULT_PORTFOLIO,help="portfolio folder: one n_<NNNN>.json file per puzzle (default: %(default)s)")
    gpu = sub.add_parser("search-gpu", help="V1.6 TensorFlow batched GPU packing optimizer")
    gpu.add_argument("--start-n", type=int, default=5,help="first puzzle of the range (default: %(default)s)")
    gpu.add_argument("--end-n", type=int, default=12,help="last puzzle of the range (default: %(default)s)")
    gpu.add_argument("--batch", type=int, default=128,help="packings optimized together in one GPU batch (default: %(default)s)")
    gpu.add_argument("--steps", type=int, default=2000,help="Adam steps per relax (default: %(default)s)")
    gpu.add_argument("--seed", type=int, default=2026,help="random seed, for reproducible runs (default: %(default)s)")
    gpu.add_argument("--penalty", type=float, default=25.0,help="weight of the overlap penalty in the energy (default: %(default)s)")
    gpu.add_argument("--lr", type=float, default=0.015,help="Adam learning rate (default: %(default)s)")
    gpu.add_argument("--check-every", type=int, default=100,help="steps between exact checks of all GPU copies (default: %(default)s)")
    gpu.add_argument("--noise", type=float, default=0.025,help="perturbation amplitude, decaying to 0 over the run (default: %(default)s)")
    gpu.add_argument("--allow-cpu", action="store_true",help="run on the CPU if TensorFlow sees no GPU (a slow smoke test) instead of stopping")
    gpu.add_argument("--portfolio", default=DEFAULT_PORTFOLIO,help="portfolio folder: one n_<NNNN>.json file per puzzle (default: %(default)s)")
    hybrid = sub.add_parser("search-hybrid", help="V1.7 GPU gradient + evolutionary packing search")
    hybrid.add_argument("--start-n", type=int, default=10,help="first puzzle of the range (default: %(default)s)")
    hybrid.add_argument("--end-n", type=int, default=12,help="last puzzle of the range (default: %(default)s)")
    hybrid.add_argument("--batch", type=int, default=128,help="packings optimized together in one GPU batch (default: %(default)s)")
    hybrid.add_argument("--steps", type=int, default=3000,help="Adam steps per relax (default: %(default)s)")
    hybrid.add_argument("--seed", type=int, default=2026,help="random seed, for reproducible runs (default: %(default)s)")
    hybrid.add_argument("--lr", type=float, default=0.012,help="Adam learning rate (default: %(default)s)")
    hybrid.add_argument("--penalty", type=float, default=30.0,help="weight of the overlap penalty in the energy (default: %(default)s)")
    hybrid.add_argument("--check-every", type=int, default=100,help="steps between exact checks of all GPU copies (default: %(default)s)")
    hybrid.add_argument("--evolve-every", type=int, default=200,help="steps between elite selection and mutation (default: %(default)s)")
    hybrid.add_argument("--mutation", type=float, default=0.08,help="size of the random mutations (default: %(default)s)")
    hybrid.add_argument("--allow-cpu", action="store_true",help="run on the CPU if TensorFlow sees no GPU (a slow smoke test) instead of stopping")
    hybrid.add_argument("--portfolio", default=DEFAULT_PORTFOLIO,help="portfolio folder: one n_<NNNN>.json file per puzzle (default: %(default)s)")
    repair = sub.add_parser("search-repair", help="V1.8 GPU hybrid plus CPU float64 SAT repair")
    repair.add_argument("--start-n",type=int,default=10,help="first puzzle of the range (default: %(default)s)")
    repair.add_argument("--end-n",type=int,default=12,help="last puzzle of the range (default: %(default)s)")
    repair.add_argument("--batch",type=int,default=128,help="packings optimized together in one GPU batch (default: %(default)s)")
    repair.add_argument("--steps",type=int,default=3000,help="Adam steps per relax (default: %(default)s)")
    repair.add_argument("--seed",type=int,default=2026,help="random seed, for reproducible runs (default: %(default)s)")
    repair.add_argument("--lr",type=float,default=0.012,help="Adam learning rate (default: %(default)s)")
    repair.add_argument("--penalty",type=float,default=30.,help="weight of the overlap penalty in the energy (default: %(default)s)")
    repair.add_argument("--check-every",type=int,default=300,help="steps between exact checks of all GPU copies (default: %(default)s)")
    repair.add_argument("--evolve-every",type=int,default=200,help="steps between elite selection and mutation (default: %(default)s)")
    repair.add_argument("--mutation",type=float,default=0.08,help="size of the random mutations (default: %(default)s)")
    repair.add_argument("--repair-top",type=int,default=8,help="best overlapping states sent to CPU repair at each check (default: %(default)s)")
    repair.add_argument("--repair-passes",type=int,default=3,help="axis re-selection passes per repair (default: %(default)s)")
    repair.add_argument("--repair-maxiter",type=int,default=180,help="SLSQP iterations per repair pass (default: %(default)s)")
    repair.add_argument("--allow-cpu",action="store_true",help="run on the CPU if TensorFlow sees no GPU (a slow smoke test) instead of stopping")
    repair.add_argument("--portfolio",default=DEFAULT_PORTFOLIO,help="portfolio folder: one n_<NNNN>.json file per puzzle (default: %(default)s)")
    compact = sub.add_parser("search-compact", help="V1.9 GPU hybrid + repair-aware selection and compactness-capped multistart repair")
    compact.add_argument("--start-n",type=int,default=11,help="first puzzle of the range (default: %(default)s)")
    compact.add_argument("--end-n",type=int,default=12,help="last puzzle of the range (default: %(default)s)")
    compact.add_argument("--batch",type=int,default=128,help="packings optimized together in one GPU batch (default: %(default)s)")
    compact.add_argument("--steps",type=int,default=3000,help="Adam steps per relax (default: %(default)s)")
    compact.add_argument("--seed",type=int,default=2026,help="random seed, for reproducible runs (default: %(default)s)")
    compact.add_argument("--lr",type=float,default=.012,help="Adam learning rate (default: %(default)s)")
    compact.add_argument("--penalty",type=float,default=30.,help="weight of the overlap penalty in the energy (default: %(default)s)")
    compact.add_argument("--check-every",type=int,default=300,help="steps between exact checks of all GPU copies (default: %(default)s)")
    compact.add_argument("--evolve-every",type=int,default=200,help="steps between elite selection and mutation (default: %(default)s)")
    compact.add_argument("--mutation",type=float,default=.08,help="size of the random mutations (default: %(default)s)")
    compact.add_argument("--repair-top",type=int,default=8,help="best overlapping states sent to CPU repair at each check (default: %(default)s)")
    compact.add_argument("--repair-passes",type=int,default=3,help="axis re-selection passes per repair (default: %(default)s)")
    compact.add_argument("--repair-maxiter",type=int,default=180,help="SLSQP iterations per repair pass (default: %(default)s)")
    compact.add_argument("--repair-restarts",type=int,default=3,help="perturbed restarts per repair (default: %(default)s)")
    compact.add_argument("--repair-jitter",type=float,default=.012,help="size of the restart perturbation (default: %(default)s)")
    compact.add_argument("--allow-cpu",action="store_true",help="run on the CPU if TensorFlow sees no GPU (a slow smoke test) instead of stopping")
    compact.add_argument("--portfolio",default=DEFAULT_PORTFOLIO,help="portfolio folder: one n_<NNNN>.json file per puzzle (default: %(default)s)")
    sweep = sub.add_parser("search-portfolio", help="V2.0 wider-range compact GPU search with per-n score accounting")
    sweep.add_argument("--start-n", type=int, default=6,help="first puzzle of the range (default: %(default)s)")
    sweep.add_argument("--end-n", type=int, default=30,help="last puzzle of the range (default: %(default)s)")
    sweep.add_argument("--batch", type=int, default=128,help="packings optimized together in one GPU batch (default: %(default)s)")
    sweep.add_argument("--steps", type=int, default=1500,help="Adam steps per relax (default: %(default)s)")
    sweep.add_argument("--seed", type=int, default=2026,help="random seed, for reproducible runs (default: %(default)s)")
    sweep.add_argument("--lr", type=float, default=.012,help="Adam learning rate (default: %(default)s)")
    sweep.add_argument("--penalty", type=float, default=30.,help="weight of the overlap penalty in the energy (default: %(default)s)")
    sweep.add_argument("--check-every", type=int, default=300,help="steps between exact checks of all GPU copies (default: %(default)s)")
    sweep.add_argument("--evolve-every", type=int, default=200,help="steps between elite selection and mutation (default: %(default)s)")
    sweep.add_argument("--mutation", type=float, default=.08,help="size of the random mutations (default: %(default)s)")
    sweep.add_argument("--repair-top", type=int, default=4,help="best overlapping states sent to CPU repair at each check (default: %(default)s)")
    sweep.add_argument("--repair-passes", type=int, default=3,help="axis re-selection passes per repair (default: %(default)s)")
    sweep.add_argument("--repair-maxiter", type=int, default=180,help="SLSQP iterations per repair pass (default: %(default)s)")
    sweep.add_argument("--repair-restarts", type=int, default=2,help="perturbed restarts per repair (default: %(default)s)")
    sweep.add_argument("--repair-jitter", type=float, default=.012,help="size of the restart perturbation (default: %(default)s)")
    sweep.add_argument("--skip-perfect-squares", action="store_true", default=False,help="skip n that are perfect squares (the grid is optimal there)")
    sweep.add_argument("--allow-cpu", action="store_true",help="run on the CPU if TensorFlow sees no GPU (a slow smoke test) instead of stopping")
    sweep.add_argument("--portfolio", default=DEFAULT_PORTFOLIO,help="portfolio folder: one n_<NNNN>.json file per puzzle (default: %(default)s)")
    sweep.add_argument("--output", default="outputs/reports/v20_sweep.csv",help="file to write the results to (default: %(default)s)")
    compare = sub.add_parser("portfolio-report", help="V2.0 portfolio contribution and grid savings report")
    compare.add_argument("--portfolio", default=DEFAULT_PORTFOLIO,help="portfolio folder: one n_<NNNN>.json file per puzzle (default: %(default)s)")
    compare.add_argument("--max-n", type=int, default=1000,help="last puzzle included (1 ... 1000) (default: %(default)s)")
    compare.add_argument("--output", default="outputs/reports/portfolio_v20.csv",help="file to write the results to (default: %(default)s)")
    diagonal = sub.add_parser("search-diagonal", help="Independent 45-degree staircase/block enumeration; dry run by default")
    diagonal.add_argument("--start-n", type=int, default=2,help="first puzzle of the range (default: %(default)s)")
    diagonal.add_argument("--end-n", type=int, default=100,help="last puzzle of the range (default: %(default)s)")
    diagonal.add_argument("--max-corner", type=int, default=10,help="largest corner staircase size tried (default: %(default)s)")
    diagonal.add_argument("--clearance", type=float, default=1e-10,help="gap kept between squares (default: %(default)s)")
    diagonal.add_argument("--apply", action="store_true", help="Save only strictly better validated candidates")
    diagonal.add_argument("--portfolio", default=DEFAULT_PORTFOLIO,help="portfolio folder: one n_<NNNN>.json file per puzzle (default: %(default)s)")
    diagonal.add_argument("--output", default="outputs/reports/diagonal_candidates.csv",help="file to write the results to (default: %(default)s)")
    propagate = sub.add_parser("search-propagation", help="V2.2 independent construction propagation (dry run by default)")
    propagate.add_argument("--start-n",type=int,default=2,help="first puzzle of the range (default: %(default)s)")
    propagate.add_argument("--end-n",type=int,default=100,help="last puzzle of the range (default: %(default)s)")
    propagate.add_argument("--remove-depth",type=int,default=3,help="build n from parents n+1 ... n+depth by removing squares (default: %(default)s)")
    propagate.add_argument("--extend-depth",type=int,default=3,help="build n from parents n-depth ... n-1 by adding squares (0 = off) (default: %(default)s)")
    propagate.add_argument("--beam",type=int,default=4,help="beam width of the square-removal search (default: %(default)s)")
    propagate.add_argument("--choices",type=int,default=16,help="edge squares tried per removal step (default: %(default)s)")
    propagate.add_argument("--apply",action="store_true",help="save improvements to the portfolio (without it the run is a dry run that saves nothing)")
    propagate.add_argument("--portfolio",default=DEFAULT_PORTFOLIO,help="portfolio folder: one n_<NNNN>.json file per puzzle (default: %(default)s)")
    propagate.add_argument("--output",default="outputs/reports/v22_propagation.csv",help="file to write the results to (default: %(default)s)")
    composition = sub.add_parser("search-composition", help="V2.3 independent two-block fault-line composition; dry run by default")
    composition.add_argument("--start-n", type=int, default=2,help="first puzzle of the range (default: %(default)s)")
    composition.add_argument("--end-n", type=int, default=1000,help="last puzzle of the range (default: %(default)s)")
    composition.add_argument("--max-block", type=int, default=80,help="largest stored block combined with a grid (default: %(default)s)")
    composition.add_argument("--grid-widths", type=int, default=5,help="grid widths tried on each side of sqrt(n - k) (default: %(default)s)")
    composition.add_argument("--apply", action="store_true",help="save improvements to the portfolio (without it the run is a dry run that saves nothing)")
    composition.add_argument("--portfolio", default=DEFAULT_PORTFOLIO,help="portfolio folder: one n_<NNNN>.json file per puzzle (default: %(default)s)")
    composition.add_argument("--output", default="outputs/reports/v23_composition.csv",help="file to write the results to (default: %(default)s)")
    slp = sub.add_parser("search-slp", help="V2.4.2 diagnostic sequential LP position/rotation refinement; dry run by default")
    slp.add_argument("--start-n",type=int,default=2,help="first puzzle of the range (default: %(default)s)")
    slp.add_argument("--end-n",type=int,default=100,help="last puzzle of the range (default: %(default)s)")
    slp.add_argument("--iterations",type=int,default=8,help="LP steps per puzzle (default: %(default)s)")
    slp.add_argument("--trust",type=float,default=.04,help="largest move per square in one step (default: %(default)s)")
    slp.add_argument("--angle-trust",type=float,default=.01,help="Max angle change in radians per iteration")
    slp.add_argument("--no-rotation",action="store_true",help="keep every angle fixed (moves only)")
    slp.add_argument("--clearance",type=float,default=1e-8,help="gap kept between squares (default: %(default)s)")
    slp.add_argument("--diagnostics",action="store_true",help="Print LP steps and exact geometry rejection reasons")
    slp.add_argument("--apply",action="store_true",help="save improvements to the portfolio (without it the run is a dry run that saves nothing)")
    slp.add_argument("--portfolio",default=DEFAULT_PORTFOLIO,help="portfolio folder: one n_<NNNN>.json file per puzzle (default: %(default)s)")
    slp.add_argument("--output",default="outputs/reports/v24_slp.csv",help="file to write the results to (default: %(default)s)")
    contact = sub.add_parser("search-contact", help="V2.5 multistart contact-aware nonlinear local optimization; dry run by default")
    contact.add_argument("--start-n",type=int,default=2,help="first puzzle of the range (default: %(default)s)")
    contact.add_argument("--end-n",type=int,default=50,help="last puzzle of the range (default: %(default)s)")
    contact.add_argument("--groups",type=int,default=12,help="clusters of squares tried (default: %(default)s)")
    contact.add_argument("--group-size",type=int,default=8,help="squares per cluster (default: %(default)s)")
    contact.add_argument("--restarts",type=int,default=2,help="trials per cluster (default: %(default)s)")
    contact.add_argument("--trust",type=float,default=.12,help="largest move per square in one step (default: %(default)s)")
    contact.add_argument("--angle-trust",type=float,default=.025,help="largest turn per square in one step, radians (default: %(default)s)")
    contact.add_argument("--no-rotation",action="store_true",help="keep every angle fixed (moves only)")
    contact.add_argument("--maxiter",type=int,default=80,help="SLSQP iterations per trial (default: %(default)s)")
    contact.add_argument("--seed",type=int,default=25,help="random seed, for reproducible runs (default: %(default)s)")
    contact.add_argument("--diagnostics",action="store_true",help="print the optimizer diagnostics for every puzzle")
    contact.add_argument("--apply",action="store_true",help="save improvements to the portfolio (without it the run is a dry run that saves nothing)")
    contact.add_argument("--portfolio",default=DEFAULT_PORTFOLIO,help="portfolio folder: one n_<NNNN>.json file per puzzle (default: %(default)s)")
    contact.add_argument("--output",default="outputs/reports/v25_contact.csv",help="file to write the results to (default: %(default)s)")
    feasible = sub.add_parser("search-feasible", help="V2.6 feasibility-first signed-contact nonlinear search; dry run by default")
    feasible.add_argument("--start-n",type=int,default=2,help="first puzzle of the range (default: %(default)s)")
    feasible.add_argument("--end-n",type=int,default=50,help="last puzzle of the range (default: %(default)s)")
    feasible.add_argument("--groups",type=int,default=12,help="clusters of squares tried (default: %(default)s)")
    feasible.add_argument("--group-size",type=int,default=8,help="squares per cluster (default: %(default)s)")
    feasible.add_argument("--restarts",type=int,default=2,help="trials per cluster (default: %(default)s)")
    feasible.add_argument("--trust",type=float,default=.12,help="largest move per square in one step (default: %(default)s)")
    feasible.add_argument("--angle-trust",type=float,default=.025,help="largest turn per square in one step, radians (default: %(default)s)")
    feasible.add_argument("--no-rotation",action="store_true",help="keep every angle fixed (moves only)")
    feasible.add_argument("--maxiter",type=int,default=80,help="SLSQP iterations per trial (default: %(default)s)")
    feasible.add_argument("--seed",type=int,default=25,help="random seed, for reproducible runs (default: %(default)s)")
    feasible.add_argument("--diagnostics",action="store_true",help="print the optimizer diagnostics for every puzzle")
    feasible.add_argument("--apply",action="store_true",help="save improvements to the portfolio (without it the run is a dry run that saves nothing)")
    feasible.add_argument("--portfolio",default=DEFAULT_PORTFOLIO,help="portfolio folder: one n_<NNNN>.json file per puzzle (default: %(default)s)")
    feasible.add_argument("--output",default="outputs/reports/v26_feasible.csv",help="file to write the results to (default: %(default)s)")
    beam = sub.add_parser("search-beam", help="V2.7 destroy/repair beam search; dry run by default")
    beam.add_argument("--start-n",type=int,default=10,help="first puzzle of the range (default: %(default)s)")
    beam.add_argument("--end-n",type=int,default=30,help="last puzzle of the range (default: %(default)s)")
    beam.add_argument("--groups",type=int,default=12,help="clusters of squares tried (default: %(default)s)")
    beam.add_argument("--remove-count",type=int,default=3,help="neighboring squares removed per attempt (default: %(default)s)")
    beam.add_argument("--beam-width",type=int,default=8,help="partial states kept per re-insertion step (default: %(default)s)")
    beam.add_argument("--candidates",type=int,default=60,help="placements tried per removed square (default: %(default)s)")
    beam.add_argument("--rotations",action="store_true",help="also try 0, 45, -45 and 90 degrees when re-inserting")
    beam.add_argument("--polish",action="store_true",help="polish an improvement with search-feasible's local search")
    beam.add_argument("--seed",type=int,default=27,help="random seed, for reproducible runs (default: %(default)s)")
    beam.add_argument("--diagnostics",action="store_true",help="print the optimizer diagnostics for every puzzle")
    beam.add_argument("--apply",action="store_true",help="save improvements to the portfolio (without it the run is a dry run that saves nothing)")
    beam.add_argument("--portfolio",default=DEFAULT_PORTFOLIO,help="portfolio folder: one n_<NNNN>.json file per puzzle (default: %(default)s)")
    beam.add_argument("--output",default="outputs/reports/v27_repair.csv",help="file to write the results to (default: %(default)s)")
    global_cmd = sub.add_parser("search-global", help="V2.8 independent complete-construction search; dry run by default")
    global_cmd.add_argument("--start-n",type=int,default=10,help="first puzzle of the range (default: %(default)s)")
    global_cmd.add_argument("--end-n",type=int,default=50,help="last puzzle of the range (default: %(default)s)")
    global_cmd.add_argument("--width-span",type=int,default=8,help="row widths tried on each side of sqrt(n) (default: %(default)s)")
    global_cmd.add_argument("--variants",type=int,default=4,help="row offset patterns per partition (default: %(default)s)")
    global_cmd.add_argument("--clearance",type=float,default=1e-9,help="gap kept between squares (default: %(default)s)")
    global_cmd.add_argument("--diagnostics",action="store_true",help="print the optimizer diagnostics for every puzzle")
    global_cmd.add_argument("--apply",action="store_true",help="save improvements to the portfolio (without it the run is a dry run that saves nothing)")
    global_cmd.add_argument("--portfolio",default=DEFAULT_PORTFOLIO,help="portfolio folder: one n_<NNNN>.json file per puzzle (default: %(default)s)")
    global_cmd.add_argument("--output",default="outputs/reports/v28_global.csv",help="file to write the results to (default: %(default)s)")
    squeeze_cmd = sub.add_parser("search-squeeze", help="V2.9 fast squeeze + neighbor transfer; dry run by default")
    _add_skip_args(squeeze_cmd)
    squeeze_cmd.add_argument("--start-n",type=int,default=2,help="first puzzle of the range (default: %(default)s)")
    squeeze_cmd.add_argument("--end-n",type=int,default=1000,help="last puzzle of the range (default: %(default)s)")
    squeeze_cmd.add_argument("--time-per-n",type=float,default=30.,help="seconds per puzzle per pass (default: %(default)s)")
    squeeze_cmd.add_argument("--passes",type=int,default=2,help="squeeze passes over the range (default: %(default)s)")
    squeeze_cmd.add_argument("--order",choices=["asc","desc"],default="desc",help="puzzle order within a pass (default: %(default)s)")
    squeeze_cmd.add_argument("--seeds",type=int,default=6,help="removal/insertion starts per neighbor")
    squeeze_cmd.add_argument("--workers",type=int,default=1,help="worker processes (1 = in this process) (default: %(default)s)")
    squeeze_cmd.add_argument("--seed",type=int,default=0,help="random seed, for reproducible runs (default: %(default)s)")
    squeeze_cmd.add_argument("--no-monotone",dest="monotone",action="store_false",help="skip the monotone fill (taking the best larger packing with squares removed)")
    squeeze_cmd.add_argument("--verbose",action="store_true",help="print every puzzle, including those that are rejected or do not improve")
    squeeze_cmd.add_argument("--apply",action="store_true",help="save improvements to the portfolio (without it the run is a dry run that saves nothing)")
    squeeze_cmd.add_argument("--portfolio",default=DEFAULT_PORTFOLIO,help="portfolio folder: one n_<NNNN>.json file per puzzle (default: %(default)s)")
    squeeze_cmd.add_argument("--output",default="outputs/reports/v29_squeeze.csv",help="file to write the results to (default: %(default)s)")
    gate = sub.add_parser("gate", help="V2.24 final GREEN/RED check of a submission CSV before upload (format, all 1000 puzzles, official metric on strings and float64, total vs --best); never submits")
    gate.add_argument("--input",required=True,help="submission CSV to check (usually the certified one)")
    gate.add_argument("--metric",default="metric/kaggle_metric.py",help="Kaggle's official metric file (default: %(default)s)")
    gate.add_argument("--best",type=float,default=None,help="your best score so far: RED unless the file beats it")
    gate.add_argument("--out",default="outputs/gate-out",help="folder for GREEN or RED and gate-report.txt (default: %(default)s)")
    gate.add_argument("--workers",type=int,default=15,help="worker processes (default: %(default)s)")
    gate.add_argument("--n-max",type=int,default=1000,help=argparse.SUPPRESS)
    cert = sub.add_parser("certify", help="Check a submission CSV with Kaggle's official metric file (needs mpmath)")
    cert.add_argument("--metric",required=True,help="path to the official metric .py")
    cert.add_argument("--input",default="outputs/submissions/submission.csv",help="submission CSV to certify (default: %(default)s)")
    cert.add_argument("--workers",type=int,default=4,help="worker processes (default: %(default)s)")
    cert.add_argument("--fix",action="store_true",help="retry rejected puzzles with larger dilation; write --output")
    cert.add_argument("--output",default="outputs/submissions/submission_certified.csv",help="certified CSV to write (with --fix, failing puzzles repaired) (default: %(default)s)")
    cert.add_argument("--report",default="outputs/reports/certify.csv",help="per-puzzle CSV report (default: %(default)s)")
    isvg = sub.add_parser("import-svg", help="Import Ellsworth catalog SVGs (square-<n>.svg); dry run by default")
    isvg.add_argument("--input-dir",required=True,help="folder with the files to import")
    isvg.add_argument("--gap",type=float,default=1e-9,help="relative dilation so contacts become certifiable")
    isvg.add_argument("--apply",action="store_true",help="save improvements to the portfolio (without it the run is a dry run that saves nothing)")
    isvg.add_argument("--portfolio",default=DEFAULT_PORTFOLIO,help="portfolio folder: one n_<NNNN>.json file per puzzle (default: %(default)s)")
    ext = sub.add_parser("search-extend", help="V2.11 L-extension of non-integer packings with grid strips; dry run by default")
    ext.add_argument("--rounds",type=int,default=3,help="L-extension passes (extended packings can be extended again) (default: %(default)s)")
    ext.add_argument("--verbose",action="store_true",help="print every puzzle, including those that are rejected or do not improve")
    ext.add_argument("--apply",action="store_true",help="save improvements to the portfolio (without it the run is a dry run that saves nothing)")
    ext.add_argument("--portfolio",default=DEFAULT_PORTFOLIO,help="portfolio folder: one n_<NNNN>.json file per puzzle (default: %(default)s)")
    itxt = sub.add_parser("import-txt", help="Import Couzo square-packing n<N>.txt files; dry run by default")
    itxt.add_argument("--input-dir",required=True,help="folder with the files to import")
    itxt.add_argument("--recursive",action="store_true",help="also search subfolders")
    itxt.add_argument("--gap",type=float,default=1e-9,help="relative dilation so contacts become certifiable")
    itxt.add_argument("--verbose",action="store_true",help="print every puzzle, including those that are rejected or do not improve")
    itxt.add_argument("--apply",action="store_true",help="save improvements to the portfolio (without it the run is a dry run that saves nothing)")
    itxt.add_argument("--portfolio",default=DEFAULT_PORTFOLIO,help="portfolio folder: one n_<NNNN>.json file per puzzle (default: %(default)s)")
    icert = sub.add_parser("import-cert", help="Import exact rational n<N>.cert witnesses (x y tan(theta/2)); dry run by default")
    icert.add_argument("--input-dir",required=True,help="folder with the files to import")
    icert.add_argument("--recursive",action="store_true",help="also search subfolders")
    icert.add_argument("--gap",type=float,default=1e-9,help="relative dilation so contacts become certifiable")
    icert.add_argument("--verbose",action="store_true",help="print every puzzle, including those that are rejected or do not improve")
    icert.add_argument("--apply",action="store_true",help="save improvements to the portfolio (without it the run is a dry run that saves nothing)")
    icert.add_argument("--portfolio",default=DEFAULT_PORTFOLIO,help="portfolio folder: one n_<NNNN>.json file per puzzle (default: %(default)s)")
    iyaml = sub.add_parser("import-yaml", help="Import Witness/v2 YAML files (jlevy n-NNN.yaml, BuddenPing pingyou-nNNN-rational.yaml); dry run by default")
    iyaml.add_argument("--input-dir",required=True,help="folder with the files to import")
    iyaml.add_argument("--recursive",action="store_true",help="also search subfolders")
    iyaml.add_argument("--gap",type=float,default=1e-9,help="relative dilation so contacts become certifiable")
    iyaml.add_argument("--verbose",action="store_true",help="print every puzzle, including those that are rejected or do not improve")
    iyaml.add_argument("--apply",action="store_true",help="save improvements to the portfolio (without it the run is a dry run that saves nothing)")
    iyaml.add_argument("--portfolio",default=DEFAULT_PORTFOLIO,help="portfolio folder: one n_<NNNN>.json file per puzzle (default: %(default)s)")
    inpz = sub.add_parser("import-npz", help="Import Living Atlas nNNN.npz packings (arrays xy, th, L); dry run by default")
    inpz.add_argument("--input-dir",required=True,help="folder with the files to import")
    inpz.add_argument("--recursive",action="store_true",help="also search subfolders")
    inpz.add_argument("--gap",type=float,default=1e-9,help="relative dilation so contacts become certifiable")
    inpz.add_argument("--verbose",action="store_true",help="print every puzzle, including those that are rejected or do not improve")
    inpz.add_argument("--apply",action="store_true",help="save improvements to the portfolio (without it the run is a dry run that saves nothing)")
    inpz.add_argument("--portfolio",default=DEFAULT_PORTFOLIO,help="portfolio folder: one n_<NNNN>.json file per puzzle (default: %(default)s)")
    basin = sub.add_parser("search-basin", help="V2.15 GPU/CPU basin hopping on chosen puzzles; dry run unless --apply")
    _add_skip_args(basin)
    basin.add_argument("--n",help="puzzle or comma list, e.g. 335 or 335,644,696")
    basin.add_argument("--top-gaps",type=int,default=0,help="the K puzzles furthest behind the best known")
    basin.add_argument("--minutes",type=float,default=10.,help="time budget per puzzle")
    basin.add_argument("--backend",choices=["gpu","cpu"],default="gpu",help="gpu: relax on the GPU with TensorFlow; cpu: relax on the CPU workers (default: %(default)s)")
    basin.add_argument("--precision",type=int,choices=[32,64],default=32,help="GPU float precision: 32 (about 7 significant digits, fastest) or 64 (about 16 digits, slower; see search-basin --self-test --precision 64)")
    basin.add_argument("--batch",type=int,default=256,help="copies relaxed together on the GPU")
    basin.add_argument("--polish",type=int,default=15,help="lowest-energy copies polished on the CPU each round")
    basin.add_argument("--steps",type=int,default=1500,help="Adam steps per GPU relax")
    basin.add_argument("--workers",type=int,default=15,help="CPU worker processes run in parallel (default: %(default)s)")
    basin.add_argument("--seed",type=int,default=0,help="random seed, for reproducible runs (default: %(default)s)")
    basin.add_argument("--self-test",action="store_true",help="check TensorFlow, the GPU and the GPU math, then exit")
    basin.add_argument("--apply",action="store_true",help="save improvements to the portfolio (without it the run is a dry run that saves nothing)")
    basin.add_argument("--portfolio",default=DEFAULT_PORTFOLIO,help="portfolio folder: one n_<NNNN>.json file per puzzle (default: %(default)s)")
    basin.add_argument("--output",default="outputs/reports/basin.csv",help="file to write the results to (default: %(default)s)")
    basin.add_argument("--seeds",type=int,default=0,help="the K puzzles whose improvement would gain most after search-extend propagates it")
    basin.add_argument("--include-records",action="store_true",help="with --seeds, also rank puzzles already at the best-known side")
    basin.add_argument("--seed-probe",type=float,default=0.005,help="with --include-records, the assumed side gain for record puzzles")
    basin.add_argument("--list",action="store_true",help="print the --seeds or --top-gaps targets and exit without searching")
    basin.add_argument("--watch",action="store_true",help="open a live window showing the best packing and the current trial")
    basin.add_argument("--watch-every",type=int,default=1,help="redraw every K rounds (improvements always redraw)")
    basin.add_argument("--watch-frames",default=None,help="also save each drawn frame as a PNG in this folder")
    gal = sub.add_parser("gallery", help="V2.23 one image per puzzle (packing, side to 16 digits, score term, wasted area, tilted squares, upright lines) plus gallery.csv and a browsable index.html")
    gal.add_argument("--n",default="1-1000",help="puzzles, e.g. 1-1000 or 400-500 or 491,540")
    gal.add_argument("--input",default=None,help="draw this submission CSV instead of the portfolio")
    gal.add_argument("--portfolio",default=DEFAULT_PORTFOLIO,help="portfolio folder: one n_<NNNN>.json file per puzzle (default: %(default)s)")
    gal.add_argument("--output-dir",default="outputs/gallery",help="folder for the images, gallery.csv and index.html (default: %(default)s)")
    gal.add_argument("--dpi",type=int,default=110,help="image resolution (default: %(default)s)")
    gal.add_argument("--workers",type=int,default=15,help="drawing processes (default: %(default)s)")
    rf = sub.add_parser("search-refill", help="V2.26 change the tilted core (turn to rational slopes, insert, grow, taper, shift), refill the upright squares exactly (wall grids + staircase positions flush to the core, max independent set MILP), then relax and LP (after Deotte's FTMC + MILP refill notebook); dry run unless --apply")
    _add_skip_args(rf)
    rf.add_argument("--n",required=True,help="puzzles, e.g. 491 or 405,407 or 400-500")
    rf.add_argument("--minutes",type=float,default=15.,help="per puzzle")
    rf.add_argument("--batch",type=int,default=64,help="starts per round (each one change + one refill on a CPU worker)")
    rf.add_argument("--kinds",default=None,help="core changes and weights, e.g. reangle_small:3,taper:2,grow_taper:2 (default: all; see README)")
    rf.add_argument("--upright-tol",default="0.5",help="squares turned less than this many degrees are stripped and refilled as upright; a comma list is sampled per start, e.g. 0.5,0.001")
    rf.add_argument("--fill-slack",type=float,default=0.02,help="refill in a box up to this much larger than your side (random per start); the relax then squeezes it below your side")
    rf.add_argument("--fill-seconds",type=float,default=10.,help="time limit of the MILP part of one refill")
    rf.add_argument("--gap",type=float,default=1e-5,help="refill and relax at your side minus this")
    rf.add_argument("--loosen",type=float,default=0.025,help="loosen-then-squeeze margin for the relax (0 = off)")
    rf.add_argument("--backend",choices=["gpu","cpu"],default="gpu",help="gpu: relax on the GPU with TensorFlow; cpu: relax on the CPU workers (default: %(default)s)")
    rf.add_argument("--precision",type=int,choices=[32,64],default=64,help="GPU float precision in bits: 64 keeps about 16 significant digits, 32 about 7 (default: %(default)s)")
    rf.add_argument("--steps",type=int,default=1500,help="Adam steps per relax (default: %(default)s)")
    rf.add_argument("--lr-start",type=float,default=0.01,help="Adam learning rate at the start of each relax (cosine schedule) (default: %(default)s)")
    rf.add_argument("--lr-end",type=float,default=1e-8,help="Adam learning rate at the end of each relax (default: %(default)s)")
    rf.add_argument("--lp-finish",type=int,default=12,help="lowest-energy starts per round that get the exact LP")
    rf.add_argument("--lp-turn-seconds",type=float,default=60.,help="seconds of angle turns (polish-angles) for a find or a close copy (0 = off) (default: %(default)s)")
    rf.add_argument("--keep-going",action="store_true",help="after an improvement, keep searching for the rest of --minutes")
    rf.add_argument("--job-limit",type=float,default=300.,help="seconds one refill or LP job may run before the workers restart (the rest of that round is dropped)")
    rf.add_argument("--max-milp",type=int,default=2000,help="largest number of undecided upright candidates given to the exact MILP; more use a greedy fill")
    rf.add_argument("--workers",type=int,default=15,help="CPU worker processes run in parallel (default: %(default)s)")
    rf.add_argument("--seed",type=int,default=0,help="random seed, for reproducible runs (default: %(default)s)")
    rf.add_argument("--log-every",type=int,default=1,help="print a status line every this many rounds (default: %(default)s)")
    rf.add_argument("--apply",action="store_true",help="save improvements to the portfolio (without it the run is a dry run that saves nothing)")
    rf.add_argument("--portfolio",default=DEFAULT_PORTFOLIO,help="portfolio folder: one n_<NNNN>.json file per puzzle (default: %(default)s)")
    rf.add_argument("--output",default="outputs/search_refill.csv",help="file to write the results to (default: %(default)s)")
    ga = sub.add_parser("search-ga", help="V2.25 island genetic algorithm (Cottaar's Santa 2025 winner, as carried to squares by grennwolf): islands at their own box sides, one weighted move per child, diagonal-mirror islands, GPU relax, exact LP; dry run unless --apply")
    _add_skip_args(ga)
    ga.add_argument("--n",required=True,help="puzzles, e.g. 412 or 405,412,491 or 400-500")
    ga.add_argument("--minutes",type=float,default=20.,help="per puzzle")
    ga.add_argument("--islands",type=int,default=8,help="islands on the ring, each with its own box side (default: %(default)s)")
    ga.add_argument("--mirror",type=int,default=2,help="how many islands keep every child mirror-symmetric across the diagonal")
    ga.add_argument("--pop",type=int,default=32,help="packings per island")
    ga.add_argument("--children",type=int,default=48,help="children per island per generation")
    ga.add_argument("--elite",type=int,default=8,help="lowest energies always kept")
    ga.add_argument("--diversity",type=float,default=0.05,help="minimum grid-feature distance for the rest of the survivors")
    ga.add_argument("--crossover",type=float,default=0.05,help="share of children made by crossover")
    ga.add_argument("--cross-ratio",type=float,default=0.1,help="crossover replaces up to this share of the squares")
    ga.add_argument("--targeting",type=float,default=0.8,help="share of picked squares aimed at overlaps of the island's best")
    ga.add_argument("--move-weights",default=None,help="change move weights, e.g. row_slide:6,region_swap:0")
    ga.add_argument("--soft",type=float,default=1e-10,help="an island's best counts as overlap-free below soft x n energy")
    ga.add_argument("--start-below",type=float,default=2e-4,help="V2.26.2: islands start this much below your side (and restart this much below the best side so far)")
    ga.add_argument("--floor-factor",type=float,default=1.0,help="V2.26.2: an island counts as overlap-free below this x the energy the relaxer reaches on your own packing at your side (0 = only --soft x n)")
    ga.add_argument("--shrink",type=float,default=2e-4,help="box shrink when an island's best is overlap-free")
    ga.add_argument("--stall",type=int,default=60,help="restart an island whose best energy has not halved in this many generations")
    ga.add_argument("--legal-every",type=int,default=10,help="exact LP on each island's best every this many generations")
    ga.add_argument("--donors",nargs="*",default=None,help="also take n+1..n+4 start packings from these submission CSVs / folders")
    ga.add_argument("--backend",choices=["gpu","cpu"],default="gpu",help="gpu: relax on the GPU with TensorFlow; cpu: relax on the CPU workers (default: %(default)s)")
    ga.add_argument("--precision",type=int,choices=[32,64],default=64,help="GPU float precision in bits: 64 keeps about 16 significant digits, 32 about 7 (default: %(default)s)")
    ga.add_argument("--steps",type=int,default=1500,help="Adam steps per generation (V2.26.2: 1500; at 300 a box 2e-4 smaller relaxes to the same energy as yours on large puzzles)")
    ga.add_argument("--lr-start",type=float,default=0.005,help="Adam learning rate at the start of each relax (cosine schedule) (default: %(default)s)")
    ga.add_argument("--lr-end",type=float,default=1e-9,help="Adam learning rate at the end of each relax (default: %(default)s)")
    ga.add_argument("--lp-turn-seconds",type=float,default=60.,help="polish-angles' angle turns on a find (0 = off)")
    ga.add_argument("--job-limit",type=float,default=180.,help="seconds one CPU job may run before the workers are restarted (the rest of that batch is dropped) (default: %(default)s)")
    ga.add_argument("--workers",type=int,default=15,help="CPU worker processes run in parallel (default: %(default)s)")
    ga.add_argument("--seed",type=int,default=0,help="random seed, for reproducible runs (default: %(default)s)")
    ga.add_argument("--log-every",type=int,default=10,help="print a status line every this many rounds (default: %(default)s)")
    ga.add_argument("--frames",default=None,help="save images to this folder: <folder>\\<output name>\\n<N>\\, every --frames-every generations and at each improvement")
    ga.add_argument("--frames-every",type=int,default=10,help="generations between saved images")
    ga.add_argument("--apply",action="store_true",help="save improvements to the portfolio (without it the run is a dry run that saves nothing)")
    ga.add_argument("--portfolio",default=DEFAULT_PORTFOLIO,help="portfolio folder: one n_<NNNN>.json file per puzzle (default: %(default)s)")
    ga.add_argument("--output",default="outputs/search_ga.csv",help="file to write the results to (default: %(default)s)")
    sf = sub.add_parser("search-soft", help="V2.27 soft-to-rigid continuation (Santiago Zazo's idea): relax disks, then harden them into squares in stages on the GPU, then the exact LP; dry run unless --apply")
    _add_skip_args(sf)
    sf.add_argument("--n",required=True,help="puzzles, e.g. 412 or 405,412,491 or 400-500")
    sf.add_argument("--minutes",type=float,default=20.,help="minutes per puzzle (default: %(default)s)")
    sf.add_argument("--batch",type=int,default=64,help="starts per round, relaxed together on the GPU (default: %(default)s)")
    sf.add_argument("--stages",default="0,0.35,0.75,1",help="shape stages b from 0 (disks) to 1 (squares); every shape is 1 wide with corner radius (1 - b)/2 (default: %(default)s)")
    sf.add_argument("--steps",type=int,default=1500,help="Adam steps per stage (default: %(default)s)")
    sf.add_argument("--hex",type=float,default=0.5,help="share of starts on a jittered hexagonal grid (the rest at random places) (default: %(default)s)")
    sf.add_argument("--start-below",type=float,default=2e-4,help="relax in a box this much below your side (default: %(default)s)")
    sf.add_argument("--finish",type=int,default=8,help="lowest-energy results per round given to the exact LP (default: %(default)s)")
    sf.add_argument("--precision",type=int,choices=[32,64],default=64,help="GPU float precision in bits: 64 keeps about 16 significant digits, 32 about 7 (default: %(default)s)")
    sf.add_argument("--lr-start",type=float,default=0.02,help="Adam learning rate at the start of each stage (cosine schedule) (default: %(default)s)")
    sf.add_argument("--lr-end",type=float,default=1e-9,help="Adam learning rate at the end of each stage (default: %(default)s)")
    sf.add_argument("--lp-turn-seconds",type=float,default=60.,help="polish-angles' angle turns on a find (0 = off) (default: %(default)s)")
    sf.add_argument("--job-limit",type=float,default=180.,help="seconds one CPU job may run before the workers are restarted (the rest of that batch is dropped) (default: %(default)s)")
    sf.add_argument("--workers",type=int,default=15,help="CPU worker processes run in parallel (default: %(default)s)")
    sf.add_argument("--seed",type=int,default=0,help="random seed, for reproducible runs (default: %(default)s)")
    sf.add_argument("--log-every",type=int,default=1,help="print a status line every this many rounds (default: %(default)s)")
    sf.add_argument("--frames",default=None,help="save images to this folder: <folder>\\<output name>\\n<N>\\, every --frames-every rounds and at each improvement")
    sf.add_argument("--frames-every",type=int,default=1,help="rounds between saved images (default: %(default)s)")
    sf.add_argument("--apply",action="store_true",help="save improvements to the portfolio (without it the run is a dry run that saves nothing)")
    sf.add_argument("--portfolio",default=DEFAULT_PORTFOLIO,help="portfolio folder: one n_<NNNN>.json file per puzzle (default: %(default)s)")
    sf.add_argument("--output",default="outputs/search_soft.csv",help="file to write the results to (default: %(default)s)")
    pf = sub.add_parser("pub-fetch", help="V2.28 download the latest outputs of the competition's public notebooks (Kaggle CLI) into pub\\<owner>__<notebook>\\")
    pf.add_argument("--top",type=int,default=20,help="notebooks taken from each --sort ordering (0: only those in --follow) (default: %(default)s)")
    pf.add_argument("--sort",default="scoreAscending,scoreDescending,dateRun",help="comma-separated Kaggle orderings, from scoreAscending, scoreDescending, dateRun, voteCount, hotness, dateCreated, commentCount; the --top of each are taken together, each notebook once (both score directions by default, since Kaggle does not say which one puts the best first here) (default: %(default)s)")
    pf.add_argument("--follow",default="pub/follow.txt",help="file of notebooks always downloaded, one owner/slug per line (# starts a comment) (default: %(default)s)")
    pf.add_argument("--exclude",default="geiserx",help="comma-separated Kaggle owners never downloaded (default: %(default)s)")
    pf.add_argument("--dest",default="pub",help="folder to download into (default: %(default)s)")
    pf.add_argument("--kaggle",default="kaggle",help='Kaggle CLI command, e.g. "python -m kaggle" (default: %(default)s)')
    gp = sub.add_parser("gap", help="V2.28 your score, what the public files in pub\\ would add, the leader's score, and the puzzles where public files beat you most")
    gp.add_argument("patterns",nargs="*",default=["pub/**/*.csv"],help='CSV files, folders or glob patterns (** searches subfolders) (default: "pub/**/*.csv")')
    gp.add_argument("--leader",type=float,default=None,help="the leader's score; without it it is read from the Kaggle leaderboard")
    gp.add_argument("--no-leaderboard",action="store_true",help="do not read the leaderboard")
    gp.add_argument("--top",type=int,default=20,help="puzzles to print (default: %(default)s)")
    gp.add_argument("--exclude",default="",help="comma-separated words: files whose path contains one are skipped")
    gp.add_argument("--gap",type=float,default=1e-9,help="relative dilation applied before the exact check, as in import-csv (default: %(default)s)")
    gp.add_argument("--kaggle",default="kaggle",help='Kaggle CLI command (default: %(default)s)')
    gp.add_argument("--portfolio",default=DEFAULT_PORTFOLIO,help="portfolio folder: one n_<NNNN>.json file per puzzle (default: %(default)s)")
    gp.add_argument("--output",default="outputs/reports/gap.csv",help="per-puzzle CSV of the public packings that beat yours (default: %(default)s)")
    rc = sub.add_parser("recombine", help="V2.28 keep the best exactly valid packing per puzzle across public files and your portfolio, then polish the improved ones; dry run unless --apply")
    rc.add_argument("patterns",nargs="*",default=["pub/**/*.csv"],help='CSV files, folders or glob patterns (** searches subfolders) (default: "pub/**/*.csv")')
    rc.add_argument("--seconds",type=float,default=60.,help="polish-angles seconds per improved puzzle after saving (0 = no polish; only with --apply) (default: %(default)s)")
    rc.add_argument("--workers",type=int,default=15,help="CPU worker processes for the polish (default: %(default)s)")
    rc.add_argument("--exclude",default="",help="comma-separated words: files whose path contains one are skipped")
    rc.add_argument("--gap",type=float,default=1e-9,help="relative dilation applied before the exact check, as in import-csv (default: %(default)s)")
    rc.add_argument("--apply",action="store_true",help="save the improvements and polish them (without it the run is a dry run that saves nothing)")
    rc.add_argument("--portfolio",default=DEFAULT_PORTFOLIO,help="portfolio folder: one n_<NNNN>.json file per puzzle (default: %(default)s)")
    rc.add_argument("--output",default="outputs/reports/recombine.csv",help="report: one row per improved puzzle with its source (default: %(default)s)")
    va = sub.add_parser("validate", help="V2.28 export --all, certify --fix and gate in one step; says which file to upload")
    va.add_argument("--best",type=float,default=None,help="your best Kaggle score: RED unless the file beats it (default: the score saved with --set-best)")
    va.add_argument("--set-best",type=float,default=None,help="only save this as your best Kaggle score (in outputs/best_score.txt) and exit")
    va.add_argument("--metric",default="metric/kaggle_metric.py",help="Kaggle's official metric file (default: %(default)s)")
    va.add_argument("--workers",type=int,default=15,help="worker processes for certify and gate (default: %(default)s)")
    va.add_argument("--submission",default="outputs/submissions/submission.csv",help="exported CSV (default: %(default)s)")
    va.add_argument("--certified",default="outputs/submissions/submission_certified.csv",help="certified CSV, the one to upload (default: %(default)s)")
    va.add_argument("--portfolio",default=DEFAULT_PORTFOLIO,help="portfolio folder: one n_<NNNN>.json file per puzzle (default: %(default)s)")
    pu = sub.add_parser("pub-update", help="V2.28 all in one: pub-fetch, gap, recombine --apply (with polish) and validate")
    pu.add_argument("--top",type=int,default=20,help="public notebooks to download (default: %(default)s)")
    pu.add_argument("--seconds",type=float,default=60.,help="polish seconds per improved puzzle (default: %(default)s)")
    pu.add_argument("--workers",type=int,default=15,help="CPU worker processes (default: %(default)s)")
    pu.add_argument("--exclude",default="geiserx",help="comma-separated Kaggle owners never downloaded (default: %(default)s)")
    pu.add_argument("--kaggle",default="kaggle",help='Kaggle CLI command (default: %(default)s)')
    pu.add_argument("--skip-fetch",action="store_true",help="use what is already in pub\\ without downloading")
    pu.add_argument("--no-leaderboard",action="store_true",help="do not read the leaderboard")
    inh = sub.add_parser("search-inherit", help="V2.22 build n from a packing of n+k with k squares removed and nearby tilted squares straightened (Ellsworth's recipe), then relax and finish exactly; dry run unless --apply")
    _add_skip_args(inh)
    inh.add_argument("--n",required=True,help="puzzles, e.g. 491 or 405,407,491 or 400-500")
    inh.add_argument("--from",dest="from_k",default="1,2",help="parents n+k for these k (e.g. 1 or 1,2,3)")
    inh.add_argument("--straighten",type=int,default=4,help="turn up to this many tilted squares near the removed ones back upright (0 = none)")
    inh.add_argument("--donors",nargs="*",default=None,help="also use the n+k packings in these submission CSVs / folders as parents")
    inh.add_argument("--minutes",type=float,default=10.,help="minutes per puzzle (default: %(default)s)")
    inh.add_argument("--gap",type=float,default=1e-5,help="relax at your side minus this (default: %(default)s)")
    inh.add_argument("--loosen",type=float,default=0.0,help="V2.25 loosen-then-squeeze: relax first in a box this much larger, then at side + loosen/5, then at the target (GPU backend; e.g. 0.025; 0 = off)")
    inh.add_argument("--backend",choices=["gpu","cpu"],default="gpu",help="gpu: relax on the GPU with TensorFlow; cpu: relax on the CPU workers (default: %(default)s)")
    inh.add_argument("--precision",type=int,choices=[32,64],default=64,help="GPU float precision in bits: 64 keeps about 16 significant digits, 32 about 7 (default: %(default)s)")
    inh.add_argument("--batch",type=int,default=128,help="starts per round")
    inh.add_argument("--steps",type=int,default=3000,help="Adam steps per relax (default: %(default)s)")
    inh.add_argument("--lr-start",type=float,default=0.02,help="Adam learning rate at the start of each relax (cosine schedule) (default: %(default)s)")
    inh.add_argument("--lr-end",type=float,default=1e-9,help="Adam learning rate at the end of each relax (default: %(default)s)")
    inh.add_argument("--polish",type=int,default=15,help="lowest-energy copies per round polished on the CPU (float64 L-BFGS) (default: %(default)s)")
    inh.add_argument("--lp-finish",type=int,default=8,help="lowest-energy copies per round that get the exact fixed-angle LP (default: %(default)s)")
    inh.add_argument("--lp-turn",type=int,default=2,help="of those, how many also get angle turns (polish-angles) when within --lp-turn-within (default: %(default)s)")
    inh.add_argument("--lp-turn-seconds",type=float,default=60.,help="seconds of angle turns (polish-angles) for a find or a close copy (0 = off) (default: %(default)s)")
    inh.add_argument("--lp-turn-within",type=float,default=1e-3,help="give angle turns to copies whose LP side is within this of your side (default: %(default)s)")
    inh.add_argument("--keep-going",action="store_true",help="after an improvement, keep searching for the rest of --minutes and keep the best")
    inh.add_argument("--job-limit",type=float,default=180.,help="seconds one CPU job may run before the workers are restarted (the rest of that batch is dropped) (default: %(default)s)")
    inh.add_argument("--squeeze-seconds",type=float,default=20.,help="seconds of CPU squeeze on each polished copy (default: %(default)s)")
    inh.add_argument("--workers",type=int,default=15,help="CPU worker processes run in parallel (default: %(default)s)")
    inh.add_argument("--seed",type=int,default=0,help="random seed, for reproducible runs (default: %(default)s)")
    inh.add_argument("--log-every",type=int,default=3,help="print a status line every this many rounds (default: %(default)s)")
    inh.add_argument("--apply",action="store_true",help="save improvements to the portfolio (without it the run is a dry run that saves nothing)")
    inh.add_argument("--portfolio",default=DEFAULT_PORTFOLIO,help="portfolio folder: one n_<NNNN>.json file per puzzle (default: %(default)s)")
    inh.add_argument("--output",default="outputs/reports/inherit.csv",help="file to write the results to (default: %(default)s)")
    spl = sub.add_parser("search-splice", help="V2.21 combine your packing of each n with other packings of the same n (donors): copy across the regions where they differ, relax, polish; dry run unless --apply")
    _add_skip_args(spl)
    spl.add_argument("--donors",nargs="+",required=True,help="submission CSVs and/or folders (of CSVs, Living Atlas nNNN.npz, or search-insert near-misses)")
    spl.add_argument("--n",default="400-1000",help="puzzles, e.g. 400-1000 or 556,601")
    spl.add_argument("--minutes",type=float,default=3.,help="time per puzzle")
    spl.add_argument("--gap",type=float,default=1e-5,help="relax at the current side minus this")
    spl.add_argument("--loosen",type=float,default=0.0,help="V2.25 loosen-then-squeeze: relax first in a box this much larger, then at side + loosen/5, then at the target (GPU backend; e.g. 0.025; 0 = off)")
    spl.add_argument("--backend",choices=["gpu","cpu"],default="gpu",help="gpu: relax on the GPU with TensorFlow; cpu: relax on the CPU workers (default: %(default)s)")
    spl.add_argument("--precision",type=int,choices=[32,64],default=64,help="GPU float precision in bits: 64 keeps about 16 significant digits, 32 about 7 (default: %(default)s)")
    spl.add_argument("--batch",type=int,default=64,help="splices relaxed together per round")
    spl.add_argument("--steps",type=int,default=3000,help="Adam steps per relax (default: %(default)s)")
    spl.add_argument("--lr-start",type=float,default=0.01,help="Adam learning rate at the start (small: splices start close to valid)")
    spl.add_argument("--lr-end",type=float,default=1e-9,help="Adam learning rate at the end of each relax (default: %(default)s)")
    spl.add_argument("--jitter",type=float,default=1e-3,help="noise on positions from the second round on")
    spl.add_argument("--polish",type=int,default=15,help="lowest-energy copies per round polished on the CPU (float64 L-BFGS) (default: %(default)s)")
    spl.add_argument("--lp-finish",type=int,default=8,help="exact fixed-angle LP on this many lowest-energy splices per round")
    spl.add_argument("--max-windows",type=int,default=64,help="largest number of window splices per donor (default: %(default)s)")
    spl.add_argument("--max-cuts",type=int,default=6,help="straight cut lines tried per axis (default: %(default)s)")
    spl.add_argument("--keep-going",action="store_true",help="after an improvement, keep splicing for the rest of --minutes and keep the best")
    spl.add_argument("--job-limit",type=float,default=180.,help="seconds one CPU job may run before the workers are restarted (the rest of that batch is dropped) (default: %(default)s)")
    spl.add_argument("--squeeze-seconds",type=float,default=20.,help="seconds of CPU squeeze on each polished copy (default: %(default)s)")
    spl.add_argument("--workers",type=int,default=15,help="CPU worker processes run in parallel (default: %(default)s)")
    spl.add_argument("--seed",type=int,default=0,help="random seed, for reproducible runs (default: %(default)s)")
    spl.add_argument("--log-every",type=int,default=5,help="print a status line every this many rounds (default: %(default)s)")
    spl.add_argument("--apply",action="store_true",help="save improvements to the portfolio (without it the run is a dry run that saves nothing)")
    spl.add_argument("--portfolio",default=DEFAULT_PORTFOLIO,help="portfolio folder: one n_<NNNN>.json file per puzzle (default: %(default)s)")
    spl.add_argument("--output",default="outputs/reports/splice.csv",help="file to write the results to (default: %(default)s)")
    ins = sub.add_parser("search-insert", help="V2.20 add one square at a time to the best packing of each band, at a side just under the grid; dry run unless --apply")
    _add_skip_args(ins)
    ins.add_argument("--bands",default=None,help="box sides m to work on, e.g. 30 or 25-31 or 20,25,30 (default 32 down to 13)")
    ins.add_argument("--n",default=None,help="instead of bands: these puzzles, each built from the saved n-1 (e.g. 876 or 876-880)")
    ins.add_argument("--list",action="store_true",help="print each band's frontier and next target, then exit")
    ins.add_argument("--gap",type=float,default=1e-3,help="target side = current side of n minus this")
    ins.add_argument("--minutes",type=float,default=10.,help="time allowed to fit each new square")
    ins.add_argument("--max-adds",type=int,default=100,help="most squares added per band")
    ins.add_argument("--loosen",type=float,default=0.0,help="V2.25 loosen-then-squeeze: relax first in a box this much larger, then at side + loosen/5, then at the target (GPU backend; e.g. 0.025; 0 = off)")
    ins.add_argument("--backend",choices=["gpu","cpu"],default="gpu",help="gpu: relax on the GPU with TensorFlow; cpu: relax on the CPU workers (default: %(default)s)")
    ins.add_argument("--precision",type=int,choices=[32,64],default=32,help="GPU float precision: 32 (about 7 significant digits, fastest) or 64 (about 16 digits, slower; see search-basin --self-test --precision 64)")
    ins.add_argument("--batch",type=int,default=128,help="copies relaxed together on the GPU")
    ins.add_argument("--polish",type=int,default=15,help="lowest-energy copies polished on the CPU each round")
    ins.add_argument("--steps",type=int,default=2000,help="Adam steps per GPU relax")
    ins.add_argument("--squeeze-seconds",type=float,default=30.,help="side squeeze after each successful insert")
    ins.add_argument("--workers",type=int,default=15,help="CPU worker processes run in parallel (default: %(default)s)")
    ins.add_argument("--seed",type=int,default=0,help="random seed, for reproducible runs (default: %(default)s)")
    ins.add_argument("--log-every",type=int,default=5,help="print a progress line every K rounds")
    ins.add_argument("--apply",action="store_true",help="save improvements to the portfolio (without it the run is a dry run that saves nothing)")
    ins.add_argument("--portfolio",default=DEFAULT_PORTFOLIO,help="portfolio folder: one n_<NNNN>.json file per puzzle (default: %(default)s)")
    ins.add_argument("--output",default="outputs/reports/insert.csv",help="file to write the results to (default: %(default)s)")
    ins.add_argument("--shake-radius",default="1.5,3.5",help="squares within this distance (min,max, drawn per copy) of the new square are shaken")
    ins.add_argument("--shake-strength",type=float,default=0.08,help="size of the shake (normal noise on positions and angles)")
    ins.add_argument("--shake-share",type=float,default=0.5,help="share of copies that get a shake (0-1)")
    ins.add_argument("--spread-share",type=float,default=0.6,help="share of copies with the parent spread over the box; the rest stay in a corner (0-1)")
    ins.add_argument("--lp-finish",type=int,default=4,help="also run the exact fixed-angle LP (polish-angles) on the K lowest-energy copies each round; 0 = off")
    ins.add_argument("--lp-turn",type=int,default=2,help="V2.20.4: copies whose LP side is within --lp-turn-within of the current side also get polish-angles' angle turns (this many per round; 0 = off)")
    ins.add_argument("--lp-turn-seconds",type=float,default=60.,help="time for the angle turns on each such copy")
    ins.add_argument("--lp-turn-within",type=float,default=1e-4,help="only copies whose LP side is at most this far above the current side get angle turns")
    ins.add_argument("--near-dir",default="outputs/insert_near",help="V2.20.5: folder for the closest arrangement found per n (n556.npz ...) and the table near_miss.csv")
    ins.add_argument("--near-table",action="store_true",help="rebuild near_miss.csv from the saved .npz near-misses, then exit")
    ins.add_argument("--near-against",default=None,help="with --near-table: compare the near-misses with this submission CSV instead of the portfolio")
    ins.add_argument("--no-near",action="store_true",help="do not start from saved near-misses (they are still saved)")
    ins.add_argument("--near-share",type=float,default=0.5,help="share of each batch built from the saved near-miss (0-1)")
    ins.add_argument("--near-jitter",type=float,default=1e-3,help="position noise on copies of the near-miss (angles get a fifth of it)")
    ins.add_argument("--job-limit",type=float,default=180.,help="V2.20.8: seconds a single CPU job (float64 polish, LP finish) may run before the workers are restarted and the job skipped; angle turns get --lp-turn-seconds plus this")
    ins.add_argument("--lr-start",type=float,default=0.02,help="Adam learning rate at the start of each relax")
    ins.add_argument("--lr-end",type=float,default=2e-5,help="Adam learning rate at the end of each relax (cosine decay)")
    ins.add_argument("--watch",action="store_true",help="live window: the parent, and the copy closest to fitting with the new square in orange")
    ins.add_argument("--watch-steps",type=int,default=100,help="with --watch, redraw every K Adam steps")
    ins.add_argument("--frames",default=None,help="V2.21.1: save an image of the copy closest to fitting, without opening a window, under FRAMES/<output name>/n<N>/ (one folder per run and per puzzle)")
    ins.add_argument("--frames-steps",type=int,default=1000,help="with --frames (and no --watch): save an image every K Adam steps")
    ins.add_argument("--watch-frames",default=None,help="also save each drawn frame as a PNG in this folder")
    band = sub.add_parser("search-band", help="V2.17 new layouts from tilted-band and V-shaped blueprints; dry run unless --apply")
    _add_skip_args(band)
    band.add_argument("--n",help="puzzle or comma list, e.g. 335 or 335,592")
    band.add_argument("--top-gaps",type=int,default=0,help="the K puzzles furthest behind the best known")
    band.add_argument("--seeds",type=int,default=0,help="the K puzzles with the largest propagated gain (as search-basin --seeds)")
    band.add_argument("--list",action="store_true",help="print the targets and exit")
    band.add_argument("--minutes",type=float,default=15.,help="time budget per puzzle")
    band.add_argument("--shapes",default="straight,double,corner,herringbone,patch,composition,redesign",help="comma list from: stacks, lframe, straight, double, v, corner, herringbone, patch, composition, redesign")
    band.add_argument("--candidates",type=int,default=30,help="blueprints built per round")
    band.add_argument("--polish",type=int,default=15,help="least-overlapping layouts polished and squeezed per round")
    band.add_argument("--squeeze-seconds",type=float,default=60.,help="squeeze time for each valid layout")
    band.add_argument("--tol",type=float,default=0.05,help="overlap allowed while building a layout")
    band.add_argument("--backend",choices=["gpu","cpu"],default="gpu",help="gpu: relax all layouts on the GPU before polishing")
    band.add_argument("--precision",type=int,choices=[32,64],default=32,help="GPU float precision: 32 (about 7 significant digits, fastest) or 64 (about 16 digits, slower; see search-basin --self-test --precision 64)")
    band.add_argument("--steps",type=int,default=1500,help="Adam steps per GPU relax")
    band.add_argument("--workers",type=int,default=15,help="CPU worker processes run in parallel (default: %(default)s)")
    band.add_argument("--seed",type=int,default=0,help="random seed, for reproducible runs (default: %(default)s)")
    band.add_argument("--watch",action="store_true",help="live window: saved best (left) and the newest layout (right)")
    band.add_argument("--watch-frames",default=None,help="also save each frame as a PNG in this folder")
    band.add_argument("--lp-seconds",type=float,default=0.,help="angle-class LP polish per valid layout (0 = translation LP only)")
    band.add_argument("--apply",action="store_true",help="save improvements to the portfolio (without it the run is a dry run that saves nothing)")
    band.add_argument("--portfolio",default=DEFAULT_PORTFOLIO,help="portfolio folder: one n_<NNNN>.json file per puzzle (default: %(default)s)")
    band.add_argument("--output",default="outputs/reports/band.csv",help="file to write the results to (default: %(default)s)")
    mks = sub.add_parser("make-skip", help="V2.28.5 write skip.txt from the portfolio: the settled puzzles (perfect squares, proven and best-known trivial packings, proven optimal) that polish-angles and the search-* commands leave out")
    mks.add_argument("--portfolio",default=DEFAULT_PORTFOLIO,help="portfolio folder: one n_<NNNN>.json file per puzzle (default: %(default)s)")
    mks.add_argument("--output",default=DEFAULT_SKIP_FILE,help="file to write (default: %(default)s)")
    pol = sub.add_parser("polish-angles", help="V2.19 exact fixed-angle LP plus angle-class trials on saved packings; dry run unless --apply")
    _add_skip_args(pol)
    pol.add_argument("--n",help="puzzle, comma list or range, e.g. 335, 335,592 or 330-1000")
    pol.add_argument("--top-gaps",type=int,default=0,help="work on the K puzzles furthest behind the best-known sides (0 = off) (default: %(default)s)")
    pol.add_argument("--seeds",type=int,default=0,help="polish the K puzzles that would gain most for search-extend (0 = off) (default: %(default)s)")
    pol.add_argument("--all",action="store_true",help="every saved non-square puzzle")
    pol.add_argument("--minutes",type=float,default=5.,help="minutes per puzzle (default: %(default)s)")
    pol.add_argument("--workers",type=int,default=15,help="CPU worker processes run in parallel (default: %(default)s)")
    pol.add_argument("--seed",type=int,default=0,help="random seed, for reproducible runs (default: %(default)s)")
    pol.add_argument("--margin",type=float,default=1e-9,help="minimum gap the LP keeps between squares; below 1e-9 the solver tolerance (1e-10) makes more results invalid")
    pol.add_argument("--deltas",default=None,help="angle turns to try, radians, largest first, e.g. 1e-2,2e-3,5e-4,1e-4,2e-5")
    pol.add_argument("--bin-deg",type=float,default=None,help="angle-class bin size in degrees (default 0.5)")
    pol.add_argument("--trust",type=float,default=None,help="how far a square may move in one LP step (default 0.25)")
    pol.add_argument("--hang-limit",type=float,default=None,help="minutes after which a puzzle still running is stopped and skipped (default 2 x --minutes + 2)")
    pol.add_argument("--single-upright",action="store_true",help="also turn upright squares next to tilted ones, one at a time")
    pol.add_argument("--apply",action="store_true",help="save improvements to the portfolio (without it the run is a dry run that saves nothing)")
    pol.add_argument("--portfolio",default=DEFAULT_PORTFOLIO,help="portfolio folder: one n_<NNNN>.json file per puzzle (default: %(default)s)")
    pol.add_argument("--output",default="outputs/reports/polish_angles.csv",help="file to write the results to (default: %(default)s)")
    return parser


def main(argv: list[str] | None = None):
    """Parse the command line and run the chosen command.

    build_parser defines one sub-command per tool, each with its options (see their help
    texts). After parsing, the matching
    branch runs the command: most hand the parsed options to a module's run(args).

    Args:
        argv (list[str] | None): the arguments; None reads them from the command line.
            Defaults to None.

    Returns:
        None. Commands print their results; some exit through SystemExit (for example gate
            exits with 0 for GREEN and 1 for RED).

    Raises:
        SystemExit: for invalid options (argparse), or from commands that exit with a code.
        ValueError: from commands given an invalid puzzle range or invalid data.
    """
    args = build_parser().parse_args(argv)
    try:
        with Spinner(args.cmd or 'squarepak'):     # its exit wipes the spinner line before the message below
            _dispatch(args)
    except KeyboardInterrupt:
        stop_on_ctrl_c()


def _dispatch(args) -> None:
    """Run the command chosen on the command line (main runs this under the spinner).

    Args:
        args (argparse.Namespace): the parsed command line; args.cmd names the command.

    Returns:
        None.
    """
    if args.cmd == "make-skip":
        run_make_skip(args)
        return
    if args.cmd == "polish-angles":
        run_polish(args)
        return
    if args.cmd == "search-band":
        run_band(args)
        return
    if args.cmd == "gate":
        run_gate(args)
        return
    if args.cmd == "gallery":
        run_gallery(args)
        return
    if args.cmd == "search-refill":
        run_refill(args)
        return
    if args.cmd == "search-ga":
        run_ga(args)
        return
    if args.cmd == "search-soft":
        run_soft(args)
        return
    if args.cmd == "pub-fetch":
        pub.fetch(args)
        return
    if args.cmd == "gap":
        pub.gap(args)
        return
    if args.cmd == "recombine":
        pub.recombine(args, build_parser)
        return
    if args.cmd == "validate":
        pub.validate(args, build_parser)
        return
    if args.cmd == "pub-update":
        pub.update(args, build_parser)
        return
    if args.cmd == "search-inherit":
        run_inherit(args)
        return
    if args.cmd == "search-splice":
        run_splice(args)
        return
    if args.cmd == "search-insert":
        run_insert(args)
        return
    if args.cmd == "search-basin":
        run_basin(args)
        return
    if args.cmd == "import-npz":
        run_npz(args)
        return
    if args.cmd == "import-yaml":
        run_yaml(args)
        return
    if args.cmd == "import-cert":
        run_cert(args)
        return
    if args.cmd == "import-txt":
        run_import_txt(args)
        return
    if args.cmd == "search-extend":
        run_extend(args)
        return
    if args.cmd == "import-svg":
        run_import_svg(args)
        return
    if args.cmd == "certify":
        run_certify(args)
        return
    if args.cmd == "search-squeeze":
        run_squeeze(args)
        return
    if args.cmd == "doctor":
        print(device_info()); print("NOTE: search-gpu uses TensorFlow GPU; legacy discovery, LP and final SAT audit remain CPU")
    elif args.cmd == "baseline":
        for n in range(1,args.max_n+1): save_best(grid(n),args.portfolio)
        print(f"Generated baseline for n=1..{args.max_n} in {args.portfolio}")
    elif args.cmd == "seed-constructive":
        p=constructive_seed(args.n); changed=save_best(p,args.portfolio)
        print(f"n={args.n}: L={validate(p).side:.9f}, improved={changed}, source={p.source}")
    elif args.cmd == "fill-missing":
        if not 1 <= args.max_n <= 1000: raise ValueError("max-n must be 1..1000")
        existing=load_portfolio(args.portfolio); added=0
        for n in range(1,args.max_n+1):
            if n not in existing:
                added += int(save_best(constructive_seed(n),args.portfolio))
        print(f"Added {added} missing configurations; existing entries preserved")
    elif args.cmd == "score":
        ps = load_portfolio(args.portfolio)
        for n,p in ps.items():
            check = validate(p)
            if not check.valid: raise ValueError(f"Invalid n={n}: {check.issues}")
        print(f"Estimated Kaggle objective (missing n scored as grid): {total_score(ps,max_n=args.max_n):.9f}")
    elif args.cmd == "optimize":
        ps = load_portfolio(args.portfolio)
        start = ps.get(args.n,grid(args.n))
        best = anneal(start,args.iterations,args.seed)
        changed = save_best(best,args.portfolio)
        print(f"n={args.n}: L={validate(best).side:.12f}; portfolio improved={changed}")
    elif args.cmd == "refine-lp":
        ps = load_portfolio(args.portfolio)
        best = refine_translations(ps.get(args.n,grid(args.n)))
        print(f"n={args.n}: L={validate(best).side:.12f}; portfolio improved={save_best(best,args.portfolio)}")
    elif args.cmd == "refine-rotation":
        ps=load_portfolio(args.portfolio)
        best=refine_rotations(ps.get(args.n,grid(args.n)),maxiter=args.maxiter)
        print(f"n={args.n}: L={validate(best).side:.12f}; portfolio improved={save_best(best,args.portfolio)}")
    elif args.cmd == "refine-batch":
        if not 1 <= args.start_n <= args.end_n <= 1000: raise ValueError("Invalid range")
        ps=load_portfolio(args.portfolio); improved=0; failed=[]
        for n in range(args.start_n,args.end_n+1):
            try:
                initial=ps.get(n,grid(n))
                best=refine_translations(initial) if args.method=="lp" else refine_rotations(initial)
                changed=save_best(best,args.portfolio); improved+=int(changed)
                print(f"n={n}: L={validate(best).side:.9f}, improved={changed}")
            except (ValueError,RuntimeError) as exc:
                failed.append((n,str(exc))); print(f"n={n}: FAILED: {exc}")
        print(f"Completed: improved={improved}, failed={len(failed)}")
        if failed: raise SystemExit(1)
    elif args.cmd == "report":
        ps=load_portfolio(args.portfolio); total,rows=write_report(ps,args.output,args.max_n)
        print(f"Score={total:.9f}; present={sum(r['present'] for r in rows)}/{args.max_n}; report={args.output}")
    elif args.cmd == "discover":
        if not 1 <= args.start_n <= args.end_n <= 1000:
            raise ValueError("Invalid puzzle range")
        existing = load_portfolio(args.portfolio)
        improved = 0
        for n in range(args.start_n, args.end_n+1):
            result = discover(n, trials=args.trials, seed=args.seed+n,
                              initial=existing.get(n), lp=args.lp)
            changed = save_best(result.packing,args.portfolio)
            improved += int(changed)
            print(f"n={n}: L={validate(result.packing).side:.9f}, "
                  f"valid_trials={result.valid_candidates}, saved={changed}, "
                  f"source={result.packing.source}")
        print(f"Discovery complete: improved={improved}; "
              f"score={total_score(load_portfolio(args.portfolio)):.9f}")
    elif args.cmd == "search-v15":
        if not 1 <= args.start_n <= args.end_n <= 80:
            raise ValueError("V1.5 CPU search supports 1..80 squares")
        current=load_portfolio(args.portfolio)
        improved=0
        for n in range(args.start_n,args.end_n+1):
            initial=current.get(n,constructive_seed(n))
            result=penalty_search(initial,starts=args.starts,iterations=args.iterations,
                                  seed=args.seed+n,penalty=args.penalty,refine=args.refine)
            saved=save_best(result.packing,args.portfolio)
            improved+=int(saved)
            print(f"n={n}: L={validate(result.packing).side:.9f}, "
                  f"saved={saved}, feasible_visits={result.feasible}, "
                  f"evaluations={result.evaluations}")
        print(f"V1.5 search complete: saved={improved}; "
              f"score={total_score(load_portfolio(args.portfolio)):.9f}")
    elif args.cmd == "search-gpu":
        if not 1 <= args.start_n <= args.end_n <= 1000:
            raise ValueError("Invalid puzzle range")
        current=load_portfolio(args.portfolio)
        improved=0
        for n in range(args.start_n,args.end_n+1):
            initial=current.get(n,constructive_seed(n))
            result=search_gpu(initial,batch=args.batch,steps=args.steps,
                              seed=args.seed+n,penalty=args.penalty,
                              learning_rate=args.lr,check_every=args.check_every,
                              noise=args.noise,require_gpu=not args.allow_cpu)
            saved=save_best(result.packing,args.portfolio)
            improved+=int(saved)
            print(f"n={n}: L={result.best_side:.9f}, saved={saved}, "
                  f"certified={result.certified}, evaluations={result.evaluations}, "
                  f"device={result.device}, seconds={result.elapsed_seconds:.2f}")
        print(f"V1.6 GPU search complete: saved={improved}; "
              f"score={total_score(load_portfolio(args.portfolio)):.9f}")
    elif args.cmd == "search-hybrid":
        if not 1 <= args.start_n <= args.end_n <= 1000:
            raise ValueError("Invalid puzzle range")
        current=load_portfolio(args.portfolio)
        improved=0
        for n in range(args.start_n,args.end_n+1):
            initial=current.get(n,constructive_seed(n))
            result=search_hybrid(initial,batch=args.batch,steps=args.steps,
                                 seed=args.seed+n,lr=args.lr,penalty=args.penalty,
                                 check_every=args.check_every,evolve_every=args.evolve_every,
                                 mutation=args.mutation,require_gpu=not args.allow_cpu)
            saved=save_best(result.packing,args.portfolio)
            improved+=int(saved)
            print(f"n={n}: L={result.best_side:.9f}, saved={saved}, "
                  f"feasible={result.feasible}/{result.checked}, "
                  f"best_raw_side={result.best_candidate_side:.6f}, "
                  f"min_overlap_penalty={result.min_overlap_penalty:.8f}, "
                  f"generations={result.generations}, device={result.device}, "
                  f"seconds={result.elapsed_seconds:.2f}",flush=True)
        print(f"V1.7 hybrid search complete: saved={improved}; "
              f"score={total_score(load_portfolio(args.portfolio)):.9f}")
    elif args.cmd == "search-repair":
        if not 1 <= args.start_n <= args.end_n <= 1000:
            raise ValueError("Invalid puzzle range")
        if not 1 <= args.repair_top <= args.batch:
            raise ValueError("repair-top must be between 1 and batch")
        current=load_portfolio(args.portfolio)
        improved=0
        for n in range(args.start_n,args.end_n+1):
            initial=current.get(n,constructive_seed(n))
            result=search_hybrid(initial,batch=args.batch,steps=args.steps,
                                 seed=args.seed+n,lr=args.lr,penalty=args.penalty,
                                 check_every=args.check_every,evolve_every=args.evolve_every,
                                 mutation=args.mutation,require_gpu=not args.allow_cpu,
                                 repair_top=args.repair_top,repair_passes=args.repair_passes,
                                 repair_maxiter=args.repair_maxiter)
            saved=save_best(result.packing,args.portfolio)
            improved+=int(saved)
            print(f"n={n}: L={result.best_side:.9f}, saved={saved}, "
                  f"raw_feasible={result.feasible}/{result.checked}, "
                  f"repair_feasible={result.repaired_feasible}/{result.repair_attempts}, "
                  f"best_raw_side={result.best_candidate_side:.6f}, "
                  f"best_repaired_side={result.best_repaired_side:.9f}, "
                  f"min_max_penetration={result.min_max_penetration:.9g}, "
                  f"device={result.device}, seconds={result.elapsed_seconds:.2f}",flush=True)
        print(f"V1.8 repair search complete: saved={improved}; "
              f"score={total_score(load_portfolio(args.portfolio)):.9f}")
    elif args.cmd == "search-compact":
        if not 1 <= args.start_n <= args.end_n <= 1000:
            raise ValueError("Invalid puzzle range")
        if not 1 <= args.repair_top <= args.batch or args.repair_restarts < 1 or args.repair_jitter < 0:
            raise ValueError("Invalid repair settings")
        current=load_portfolio(args.portfolio)
        improved=0
        for n in range(args.start_n,args.end_n+1):
            initial=current.get(n,constructive_seed(n))
            result=search_hybrid(initial,batch=args.batch,steps=args.steps,
                                 seed=args.seed+n,lr=args.lr,penalty=args.penalty,
                                 check_every=args.check_every,evolve_every=args.evolve_every,
                                 mutation=args.mutation,require_gpu=not args.allow_cpu,
                                 repair_top=args.repair_top,repair_passes=args.repair_passes,
                                 repair_maxiter=args.repair_maxiter,compact_repair=True,
                                 repair_restarts=args.repair_restarts,repair_jitter=args.repair_jitter)
            saved=save_best(result.packing,args.portfolio)
            improved+=int(saved)
            print(f"n={n}: L={result.best_side:.9f}, saved={saved}, "
                  f"raw_feasible={result.feasible}/{result.checked}, "
                  f"repair_feasible={result.repaired_feasible}/{result.repair_attempts}, "
                  f"best_raw_side={result.best_candidate_side:.6f}, "
                  f"best_repaired_side={result.best_repaired_side:.9f}, "
                  f"min_max_penetration={result.min_max_penetration:.9g}, "
                  f"device={result.device}, seconds={result.elapsed_seconds:.2f}",flush=True)
        print(f"V1.9 compact repair complete: saved={improved}; "
              f"score={total_score(load_portfolio(args.portfolio)):.9f}")
    elif args.cmd == "search-diagonal":
        if args.clearance <= 0 or args.clearance > 1e-5:
            raise ValueError("clearance must be positive and <= 1e-5")
        current = load_portfolio(args.portfolio)
        report_path = Path(args.output)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        improved = 0
        tested = 0
        projected_gain = 0.0
        total = args.end_n - args.start_n + 1
        start_time = time.perf_counter()
        print(f"Diagonal search: enumerating shapes for n={args.start_n}..{args.end_n}; "
              f"per-puzzle progress begins after enumeration completes.", flush=True)
        shapes = enumerate_shapes(args.start_n, args.end_n, args.max_corner, progress=True)
        print(f"Enumeration complete: {len(shapes)} candidate puzzle sizes; "
              f"elapsed={time.perf_counter()-start_time:.1f}s", flush=True)
        with report_path.open('w', newline='', encoding='utf-8') as handle:
            writer = csv.writer(handle)
            writer.writerow(['n', 'existing_side', 'candidate_side', 'score_gain', 'saved', 'source'])
            for index, n in enumerate(range(args.start_n, args.end_n + 1), 1):
                entry = shapes.get(n)
                p = construct(entry[1], args.clearance) if entry is not None else None
                check = validate(p, tolerance=0.) if p is not None else None
                if check is None or not check.valid or p.n != n:
                    status = "no candidate" if entry is None else "invalid candidate"
                    writer.writerow([n, '', '', '', False, status])
                    elapsed = time.perf_counter() - start_time
                    eta = elapsed / index * (total - index)
                    print(f"[{index:4d}/{total}] n={n:4d} | {100*index/total:5.1f}% | "
                          f"{status} | elapsed={elapsed:.1f}s | ETA={eta:.1f}s", flush=True)
                    continue
                tested += 1
                candidate_side = check.side
                old_side = validate(current[n]).side if n in current else math.ceil(math.sqrt(n))
                gain = max(0., (old_side - candidate_side) / math.sqrt(n))
                saved = False
                if gain > 1e-10:
                    projected_gain += gain
                    if args.apply:
                        saved = save_best(p, args.portfolio)
                        if saved:
                            current[n] = p
                            improved += 1
                writer.writerow([n, f'{old_side:.12f}', f'{candidate_side:.12f}',
                                 f'{gain:.12f}', saved, p.source])
                elapsed = time.perf_counter() - start_time
                eta = elapsed / index * (total - index)
                status = 'improved' if gain > 1e-10 else 'unchanged'
                print(f"[{index:4d}/{total}] n={n:4d} | {100*index/total:5.1f}% | "
                      f"{status} | gain={gain:.9f} | saved={saved} | "
                      f"elapsed={elapsed:.1f}s | ETA={eta:.1f}s", flush=True)
        print(f"Diagonal enumeration: valid={tested}, saved={improved}, "
              f"projected_gain={projected_gain:.9f}, applied={args.apply}, report={report_path}")
        print(f"Estimated portfolio score: {total_score(current):.9f}")
    elif args.cmd == "search-global":
        if not 1 <= args.start_n <= args.end_n <= 1000: raise ValueError("Invalid puzzle range")
        current=load_portfolio(args.portfolio)
        path=Path(args.output);path.parent.mkdir(parents=True,exist_ok=True)
        began=time.perf_counter();total=args.end_n-args.start_n+1
        improved=saved_count=errors=0;gain_total=0.
        with path.open('w',newline='',encoding='utf8') as handle:
            writer=csv.writer(handle)
            writer.writerow(['n','old_side','best_constructed_side','gain','attempted','valid','invalid','pruned','family','saved','status'])
            for index,n in enumerate(range(args.start_n,args.end_n+1),1):
                old=current.get(n,grid(n));old_side=enclosing_side(old)
                status='no improvement';saved=False;gain=0.;stats=None
                try:
                    stats=search_global(n,old_side,args.width_span,args.variants,args.clearance)
                    if stats.packing is not None and stats.best_side < old_side-1e-8:
                        gain=(old_side-stats.best_side)/math.sqrt(n)
                        improved+=1;gain_total+=gain;status='improved'
                        if args.apply:
                            saved=save_best(stats.packing,args.portfolio)
                            if saved:current[n]=stats.packing;saved_count+=1
                except Exception as exc:
                    errors+=1;status=f'error: {exc}'
                attempted=stats.attempted if stats else 0
                valid=stats.valid if stats else 0
                invalid=stats.invalid if stats else 0
                pruned=attempted-valid-invalid
                best=stats.best_side if stats else math.inf
                family=stats.best_family if stats else ''
                writer.writerow([n,f'{old_side:.12f}',f'{best:.12f}' if math.isfinite(best) else '',f'{gain:.12f}',attempted,valid,invalid,pruned,family,saved,status]);handle.flush()
                elapsed=time.perf_counter()-began;eta=elapsed/index*(total-index)
                print(f'[{index:4d}/{total}] n={n:4d} | {100*index/total:5.1f}% | {status} | '
                      f'gain={gain:.9f} | valid={valid}/{attempted} | saved={saved} | '
                      f'elapsed={elapsed:.1f}s | ETA={eta:.1f}s',flush=True)
                if args.diagnostics:print(f'    best_constructed={best:.12f}, old={old_side:.12f}, invalid={invalid}, pruned={pruned}, family={family}',flush=True)
        print(f'Global: improvements={improved}, saved={saved_count}, errors={errors}, '
              f'projected_gain={gain_total:.9f}, applied={args.apply}, report={path}')
        print(f'Estimated portfolio score: {total_score(current):.9f}')
    elif args.cmd == "search-contact":
        if not 1 <= args.start_n <= args.end_n <= 1000:raise ValueError("Invalid puzzle range")
        current=load_portfolio(args.portfolio)
        report=Path(args.output);report.parent.mkdir(parents=True,exist_ok=True)
        total=args.end_n-args.start_n+1;began=time.perf_counter()
        improved=saved_count=errors=0;total_gain=0.
        with report.open('w',newline='',encoding='utf8') as handle:
            writer=csv.writer(handle)
            writer.writerow(['n','old_side','new_side','gain','attempted','accepted','contacts','status','saved','diagnostics'])
            for index,n in enumerate(range(args.start_n,args.end_n+1),1):
                start=current.get(n,grid(n));old=enclosing_side(start)
                new=old;gain=0.;attempted=accepted=contacts=0;status='unchanged';saved=False;diagnostics=()
                try:
                    result=refine_contact(start,groups=args.groups,group_size=args.group_size,
                        restarts=args.restarts,trust=args.trust,angle_trust=args.angle_trust,
                        rotate=not args.no_rotation,maxiter=args.maxiter,seed=args.seed+n)
                    attempted=result.attempted;accepted=result.accepted;contacts=result.contacts;diagnostics=result.diagnostics
                    check=validate(result.packing,tolerance=0.)
                    if check.valid and check.side<old-1e-8:
                        new=check.side;gain=(old-new)/math.sqrt(n);improved+=1;total_gain+=gain;status='improved'
                        if args.apply:
                            saved=save_best(result.packing,args.portfolio)
                            if saved:current[n]=result.packing;saved_count+=1
                    else:status=result.status
                except (ValueError,RuntimeError) as exc:
                    status='ERROR: '+str(exc);errors+=1
                writer.writerow([n,f'{old:.12f}',f'{new:.12f}',f'{gain:.12f}',attempted,accepted,contacts,status,saved,' | '.join(diagnostics)])
                elapsed=time.perf_counter()-began;eta=elapsed/index*(total-index)
                print(f'[{index:4d}/{total}] n={n:4d} | {100*index/total:5.1f}% | '
                      f'{status} | gain={gain:.9f} | saved={saved} | elapsed={elapsed:.1f}s | ETA={eta:.1f}s',flush=True)
                if args.diagnostics:
                    for message in diagnostics:print('    '+message,flush=True)
        print(f'Contact: improvements={improved}, saved={saved_count}, errors={errors}, '
              f'projected_gain={total_gain:.9f}, applied={args.apply}, report={report}')
        print(f'Estimated portfolio score: {total_score(current):.9f}')
    elif args.cmd == "search-beam":
        if not 1 <= args.start_n <= args.end_n <= 1000:raise ValueError("Invalid puzzle range")
        current=load_portfolio(args.portfolio)
        report=Path(args.output);report.parent.mkdir(parents=True,exist_ok=True)
        total=args.end_n-args.start_n+1;began=time.perf_counter()
        improved=saved_count=errors=0;total_gain=0.
        with report.open('w',newline='',encoding='utf8') as handle:
            writer=csv.writer(handle)
            writer.writerow(['n','old_side','new_side','gain','attempted','accepted','status','saved','diagnostics'])
            for index,n in enumerate(range(args.start_n,args.end_n+1),1):
                start=current.get(n,grid(n));old=enclosing_side(start)
                new=old;gain=0.;attempted=accepted=0;status='unchanged';saved=False;diagnostics=()
                try:
                    result=refine_repair(start,groups=args.groups,remove_count=args.remove_count,
                        beam_width=args.beam_width,candidates=args.candidates,rotations=args.rotations,
                        polish=args.polish,seed=args.seed+n)
                    attempted=result.attempted;accepted=result.accepted;diagnostics=result.diagnostics
                    check=validate(result.packing,tolerance=0.)
                    if check.valid and check.side<old-1e-8:
                        new=check.side;gain=(old-new)/math.sqrt(n);improved+=1;total_gain+=gain;status='improved'
                        if args.apply:
                            saved=save_best(result.packing,args.portfolio)
                            if saved:current[n]=result.packing;saved_count+=1
                    else:status=result.status
                except (ValueError,RuntimeError) as exc:
                    status='ERROR: '+str(exc);errors+=1
                writer.writerow([n,f'{old:.12f}',f'{new:.12f}',f'{gain:.12f}',attempted,accepted,status,saved,' | '.join(diagnostics)])
                elapsed=time.perf_counter()-began;eta=elapsed/index*(total-index)
                print(f'[{index:4d}/{total}] n={n:4d} | {100*index/total:5.1f}% | '
                      f'{status} | gain={gain:.9f} | saved={saved} | elapsed={elapsed:.1f}s | ETA={eta:.1f}s',flush=True)
                if args.diagnostics:
                    for message in diagnostics:print('    '+message,flush=True)
        print(f'Repair: improvements={improved}, saved={saved_count}, errors={errors}, '
              f'projected_gain={total_gain:.9f}, applied={args.apply}, report={report}')
        print(f'Estimated portfolio score: {total_score(current):.9f}')
    elif args.cmd == "search-feasible":
        if not 1 <= args.start_n <= args.end_n <= 1000:raise ValueError("Invalid puzzle range")
        current=load_portfolio(args.portfolio)
        report=Path(args.output);report.parent.mkdir(parents=True,exist_ok=True)
        total=args.end_n-args.start_n+1;began=time.perf_counter()
        improved=saved_count=errors=0;total_gain=0.
        with report.open('w',newline='',encoding='utf8') as handle:
            writer=csv.writer(handle)
            writer.writerow(['n','old_side','new_side','gain','attempted','accepted','contacts','status','saved','diagnostics'])
            for index,n in enumerate(range(args.start_n,args.end_n+1),1):
                start=current.get(n,grid(n));old=enclosing_side(start)
                new=old;gain=0.;attempted=accepted=contacts=0;status='unchanged';saved=False;diagnostics=()
                try:
                    result=refine_feasible(start,groups=args.groups,group_size=args.group_size,
                        restarts=args.restarts,trust=args.trust,angle_trust=args.angle_trust,
                        rotate=not args.no_rotation,maxiter=args.maxiter,seed=args.seed+n)
                    attempted=result.attempted;accepted=result.accepted;contacts=result.contacts;diagnostics=result.diagnostics
                    check=validate(result.packing,tolerance=0.)
                    if check.valid and check.side<old-1e-8:
                        new=check.side;gain=(old-new)/math.sqrt(n);improved+=1;total_gain+=gain;status='improved'
                        if args.apply:
                            saved=save_best(result.packing,args.portfolio)
                            if saved:current[n]=result.packing;saved_count+=1
                    else:status=result.status
                except (ValueError,RuntimeError) as exc:
                    status='ERROR: '+str(exc);errors+=1
                writer.writerow([n,f'{old:.12f}',f'{new:.12f}',f'{gain:.12f}',attempted,accepted,contacts,status,saved,' | '.join(diagnostics)])
                elapsed=time.perf_counter()-began;eta=elapsed/index*(total-index)
                print(f'[{index:4d}/{total}] n={n:4d} | {100*index/total:5.1f}% | '
                      f'{status} | gain={gain:.9f} | saved={saved} | elapsed={elapsed:.1f}s | ETA={eta:.1f}s',flush=True)
                if args.diagnostics:
                    for message in diagnostics:print('    '+message,flush=True)
        print(f'Feasible: improvements={improved}, saved={saved_count}, errors={errors}, '
              f'projected_gain={total_gain:.9f}, applied={args.apply}, report={report}')
        print(f'Estimated portfolio score: {total_score(current):.9f}')
    elif args.cmd == "search-slp":
        if not 1 <= args.start_n <= args.end_n <= 1000:
            raise ValueError("Invalid SLP puzzle range")
        current=load_portfolio(args.portfolio)
        path=Path(args.output);path.parent.mkdir(parents=True,exist_ok=True)
        total=args.end_n-args.start_n+1
        began=time.perf_counter();improved=saved_count=failures=0;gain_total=0.
        with path.open('w',newline='',encoding='utf-8') as handle:
            writer=csv.writer(handle)
            writer.writerow(['n','old_side','new_side','gain','iterations','accepted','attempted','status','saved','diagnostics'])
            for index,n in enumerate(range(args.start_n,args.end_n+1),1):
                start=current.get(n,grid(n))
                old=enclosing_side(start)
                status='unchanged';saved=False;accepted=attempted=iters=0;new=old;gain=0.;diagnostics=()
                try:
                    result=refine_slp(start,iterations=args.iterations,trust=args.trust,
                        angle_trust=args.angle_trust,clearance=args.clearance,
                        allow_rotation=not args.no_rotation)
                    accepted=result.accepted;attempted=result.attempted;iters=result.iterations;diagnostics=result.diagnostics
                    check=validate(result.packing,tolerance=0.)
                    if check.valid and check.side<old-1e-8:
                        new=check.side;gain=(old-new)/math.sqrt(n)
                        improved+=1;gain_total+=gain;status='improved'
                        if args.apply:
                            saved=save_best(result.packing,args.portfolio)
                            if saved: current[n]=result.packing;saved_count+=1
                    else:status=result.status
                except (ValueError,RuntimeError) as exc:
                    status='ERROR: '+str(exc);failures+=1
                writer.writerow([n,f'{old:.12f}',f'{new:.12f}',f'{gain:.12f}',iters,accepted,attempted,status,saved,' | '.join(diagnostics)])
                elapsed=time.perf_counter()-began
                eta=elapsed/index*(total-index)
                print(f'[{index:4d}/{total}] n={n:4d} | {100*index/total:5.1f}% | '
                      f'{status} | gain={gain:.9f} | saved={saved} | '
                      f'elapsed={elapsed:.1f}s | ETA={eta:.1f}s',flush=True)
                if args.diagnostics:
                    for message in diagnostics: print('    '+message,flush=True)
        print(f'SLP: improvements={improved}, saved={saved_count}, errors={failures}, '
              f'projected_gain={gain_total:.9f}, applied={args.apply}, report={path}')
        print(f'Estimated portfolio score: {total_score(current):.9f}')
    elif args.cmd == "search-composition":
        if not 2 <= args.start_n <= args.end_n <= 1000 or args.max_block < 1 or args.grid_widths < 1:
            raise ValueError("Invalid composition search settings")
        current = load_portfolio(args.portfolio)
        # Fixed snapshot makes the search deterministic; no recursive feedback.
        seeds = dict(current)
        report_path = Path(args.output)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        total = args.end_n - args.start_n + 1
        started = time.perf_counter()
        improvements = saved_count = 0
        gain_total = 0.0
        with report_path.open('w', newline='', encoding='utf-8') as handle:
            writer = csv.writer(handle)
            writer.writerow(['n','parent_n','grid_width','axis','old_side','new_side','score_gain','saved','status'])
            for index, n in enumerate(range(args.start_n, args.end_n + 1), 1):
                old_side = enclosing_side(current[n]) if n in current else math.ceil(math.sqrt(n))
                result = best_candidate(seeds, n, old_side, args.max_block, args.grid_widths)
                status = 'unchanged'; gain = 0.; saved = False
                parent_n = width = axis = ''; new_side = old_side
                if result is not None:
                    candidate, parent_n, width, axis = result
                    check = validate(candidate, tolerance=0.)
                    if check.valid and candidate.n == n and check.side < old_side - 1e-7:
                        new_side = check.side
                        gain = (old_side - new_side) / math.sqrt(n)
                        improvements += 1; gain_total += gain
                        status = 'improved'
                        if args.apply:
                            saved = save_best(candidate, args.portfolio)
                            if saved:
                                current[n] = candidate
                                saved_count += 1
                    else:
                        status = 'candidate rejected'
                writer.writerow([n,parent_n,width,axis,f'{old_side:.12f}',f'{new_side:.12f}',f'{gain:.12f}',saved,status])
                elapsed = time.perf_counter() - started
                eta = elapsed / index * (total - index)
                print(f'[{index:4d}/{total}] n={n:4d} | {100*index/total:5.1f}% | '
                      f'{status} | gain={gain:.9f} | saved={saved} | '
                      f'elapsed={elapsed:.1f}s | ETA={eta:.1f}s', flush=True)
        print(f'Composition: improvements={improvements}, saved={saved_count}, '
              f'projected_gain={gain_total:.9f}, applied={args.apply}, report={report_path}')
        print(f'Estimated portfolio score: {total_score(current):.9f}')
    elif args.cmd == "search-propagation":
        current=load_portfolio(args.portfolio)
        best={}
        attempted=0
        for proposal in proposals(current,args.start_n,args.end_n,args.remove_depth,
                                  args.extend_depth,args.beam,args.choices):
            attempted+=1
            p=proposal.packing; n=p.n
            result=validate(p,tolerance=0.)
            if not result.valid: continue
            old=current.get(n,grid(n))
            old_side=validate(old).side
            if result.side>=old_side-1e-10: continue
            if n not in best or result.side<best[n][0]:
                best[n]=(result.side,p,proposal.parent_n,proposal.method)
        report_path=Path(args.output);report_path.parent.mkdir(parents=True,exist_ok=True)
        projected=0.;saved_count=0
        with report_path.open('w',newline='',encoding='utf-8') as handle:
            writer=csv.writer(handle)
            writer.writerow(['n','parent_n','method','old_side','candidate_side','score_gain','saved'])
            for n,(side,p,parent,method) in sorted(best.items()):
                old=current.get(n,grid(n)); old_side=validate(old).side
                gain=(old_side-side)/math.sqrt(n)
                saved=save_best(p,args.portfolio) if args.apply else False
                if saved:current[n]=p;saved_count+=1
                projected+=gain
                writer.writerow([n,parent,method,f'{old_side:.12f}',f'{side:.12f}',f'{gain:.12f}',saved])
                print(f'n={n}: parent={parent}, method={method}, old={old_side:.9f}, '
                      f'new={side:.9f}, gain={gain:.9f}, saved={saved}',flush=True)
        print(f'Propagation: tested={attempted}, improvements={len(best)}, saved={saved_count}, '
              f'projected_gain={projected:.9f}, applied={args.apply}, report={report_path}')
        print(f'Estimated portfolio score: {total_score(current):.9f}')
    elif args.cmd == "portfolio-report":
        score_value, rows = write_report(load_portfolio(args.portfolio),args.output,args.max_n)
        print(f"Portfolio report: {args.output}; puzzles={len(rows)}; estimated score={score_value:.9f}")
        for row in sorted(rows,key=lambda r:r["improvement"],reverse=True)[:10]:
            if row["improvement"] > 1e-10:
                print(f"n={row['n']}: side={row['side']:.9f}, grid saving={row['improvement']:.9f}, source={row['source']}")
    elif args.cmd == "search-portfolio":
        if not 1 <= args.start_n <= args.end_n <= 1000: raise ValueError("Invalid puzzle range")
        if args.batch < 1 or args.steps < 1 or args.check_every < 1 or args.evolve_every < 1: raise ValueError("Invalid search budget")
        if not 1 <= args.repair_top <= args.batch or args.repair_restarts < 1 or args.repair_jitter < 0: raise ValueError("Invalid repair settings")
        current=load_portfolio(args.portfolio)
        initial_score=total_score(current)
        report_path=Path(args.output); report_path.parent.mkdir(parents=True,exist_ok=True)
        fieldnames=['n','old_side','new_side','saved','score_gain','cumulative_score','raw_feasible','raw_checked','repair_feasible','repair_attempts','best_raw_side','best_repaired_side','min_max_penetration','device','seconds']
        with report_path.open('w',newline='',encoding='utf-8') as handle:
            writer=csv.DictWriter(handle,fieldnames=fieldnames); writer.writeheader()
            for n in range(args.start_n,args.end_n+1):
                if args.skip_perfect_squares and math.isqrt(n)**2==n:
                    print(f"n={n}: skipped perfect square",flush=True)
                    continue
                incumbent=current.get(n,constructive_seed(n))
                old_side=validate(incumbent).side
                old_contribution=contribution(incumbent) if n in current else grid_contribution(n)
                result=search_hybrid(incumbent,batch=args.batch,steps=args.steps,
                    seed=args.seed+n,lr=args.lr,penalty=args.penalty,
                    check_every=args.check_every,evolve_every=args.evolve_every,
                    mutation=args.mutation,require_gpu=not args.allow_cpu,
                    repair_top=args.repair_top,repair_passes=args.repair_passes,
                    repair_maxiter=args.repair_maxiter,compact_repair=True,
                    repair_restarts=args.repair_restarts,repair_jitter=args.repair_jitter)
                saved=save_best(result.packing,args.portfolio)
                if saved: current[n]=result.packing
                new_side=validate(current.get(n,incumbent)).side
                new_contribution=contribution(current[n]) if n in current else grid_contribution(n)
                gain=max(0.,old_contribution-new_contribution)
                row=dict(n=n,old_side=f'{old_side:.12f}',new_side=f'{new_side:.12f}',saved=saved,
                    score_gain=f'{gain:.12f}',cumulative_score=f'{total_score(current):.12f}',
                    raw_feasible=result.feasible,raw_checked=result.checked,
                    repair_feasible=result.repaired_feasible,repair_attempts=result.repair_attempts,
                    best_raw_side=f'{result.best_candidate_side:.9f}',
                    best_repaired_side=f'{result.best_repaired_side:.9f}',
                    min_max_penetration=f'{result.min_max_penetration:.12g}',
                    device=result.device,seconds=f'{result.elapsed_seconds:.2f}')
                writer.writerow(row);handle.flush()
                print(f"n={n}: L={new_side:.9f}, saved={saved}, gain={gain:.9f}, "
                      f"repair_feasible={result.repaired_feasible}/{result.repair_attempts}, "
                      f"seconds={result.elapsed_seconds:.2f}, score={total_score(current):.9f}",flush=True)
        final_score=total_score(load_portfolio(args.portfolio))
        print(f"V2.0 sweep complete: score={final_score:.9f}; improvement={initial_score-final_score:.9f}; report={report_path}")
    elif args.cmd == "import-csv":
        run_csv(args)
    elif args.cmd == "plot":
        ps=load_portfolio(args.portfolio); p=ps.get(args.n,grid(args.n))
        Path(args.output).parent.mkdir(parents=True,exist_ok=True)
        save_plot(p,args.output); print(args.output)
    elif args.cmd == "export":
        count=export_csv(load_portfolio(args.portfolio),args.output,only_improved=not args.all,safety_gap=args.safety_gap)
        print(f"Exported {count} rows to {args.output}; run official Kaggle metric before uploading")
    elif args.cmd == "audit":
        puzzles,rows=audit_csv(args.input)
        print(f"Local float64 audit PASSED: {puzzles} puzzles, {rows} rows; NOT official certification")

if __name__ == "__main__": main()
