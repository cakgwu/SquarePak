import argparse
from pathlib import Path
from squarepak.compute import device_info
from squarepak.packing.grid import grid
from squarepak.packing.constructive import constructive_seed
from squarepak.portfolio.store import save_best, load_portfolio
from squarepak.validation.checks import validate
from squarepak.scoring import total_score
from squarepak.optimizers.anneal import anneal
from squarepak.optimizers.slp import refine_translations
from squarepak.optimizers.rotation import refine_rotations
from squarepak.analysis import write_report
from squarepak.importers.csv_import import import_csv
from squarepak.submission import export_csv, audit_csv
from squarepak.visualization.plot import save_plot
from squarepak.optimizers.discovery import discover
from squarepak.optimizers.penalty_search import search as penalty_search
from squarepak.optimizers.gpu_search import search_gpu, gpu_available
from squarepak.optimizers.hybrid_gpu import search_hybrid

DEFAULT_PORTFOLIO = "outputs/portfolio"

def main():
    parser = argparse.ArgumentParser(prog="squarepak")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor")
    baseline = sub.add_parser("baseline"); baseline.add_argument("--max-n",type=int,default=1000); baseline.add_argument("--portfolio",default=DEFAULT_PORTFOLIO)
    seed = sub.add_parser("seed-constructive"); seed.add_argument("--n",type=int,default=5); seed.add_argument("--portfolio",default=DEFAULT_PORTFOLIO)
    score = sub.add_parser("score"); score.add_argument("--portfolio",default=DEFAULT_PORTFOLIO); score.add_argument("--max-n",type=int,default=1000)
    fill = sub.add_parser("fill-missing"); fill.add_argument("--max-n",type=int,default=1000); fill.add_argument("--portfolio",default=DEFAULT_PORTFOLIO)
    optimize = sub.add_parser("optimize"); optimize.add_argument("--n",type=int,required=True); optimize.add_argument("--iterations",type=int,default=3000); optimize.add_argument("--seed",type=int,default=42); optimize.add_argument("--portfolio",default=DEFAULT_PORTFOLIO)
    lp = sub.add_parser("refine-lp"); lp.add_argument("--n",type=int,required=True); lp.add_argument("--portfolio",default=DEFAULT_PORTFOLIO)
    rotate = sub.add_parser("refine-rotation"); rotate.add_argument("--n",type=int,required=True); rotate.add_argument("--maxiter",type=int,default=120); rotate.add_argument("--portfolio",default=DEFAULT_PORTFOLIO)
    batch = sub.add_parser("refine-batch"); batch.add_argument("--start-n",type=int,default=2); batch.add_argument("--end-n",type=int,default=20); batch.add_argument("--method",choices=["lp","rotation"],default="lp"); batch.add_argument("--portfolio",default=DEFAULT_PORTFOLIO)
    report = sub.add_parser("report"); report.add_argument("--max-n",type=int,default=1000); report.add_argument("--portfolio",default=DEFAULT_PORTFOLIO); report.add_argument("--output",default="outputs/reports/portfolio.csv")
    importer = sub.add_parser("import-csv", help="Import competition-format submission CSVs (one file or a folder); dry run by default")
    importer.add_argument("--input",required=True,help="a submission .csv file, or a folder of them")
    importer.add_argument("--apply",action="store_true")
    importer.add_argument("--gap",type=float,default=1e-9,help="relative dilation applied on import, as for the other importers")
    importer.add_argument("--verbose",action="store_true")
    importer.add_argument("--portfolio",default=DEFAULT_PORTFOLIO)
    plot = sub.add_parser("plot"); plot.add_argument("--n",type=int,required=True); plot.add_argument("--portfolio",default=DEFAULT_PORTFOLIO); plot.add_argument("--output",default="outputs/packing.png")
    export = sub.add_parser("export"); export.add_argument("--portfolio",default=DEFAULT_PORTFOLIO); export.add_argument("--output",default="outputs/submissions/submission.csv"); export.add_argument("--all",action="store_true"); export.add_argument("--safety-gap",type=float,default=1e-10,help="relative dilation before writing")
    audit = sub.add_parser("audit"); audit.add_argument("--input",required=True)
    discover_cmd = sub.add_parser("discover", help="Independent multi-start constructive search")
    discover_cmd.add_argument("--start-n", type=int, default=2)
    discover_cmd.add_argument("--end-n", type=int, default=20)
    discover_cmd.add_argument("--trials", type=int, default=100)
    discover_cmd.add_argument("--seed", type=int, default=42)
    discover_cmd.add_argument("--lp", action="store_true")
    discover_cmd.add_argument("--portfolio", default=DEFAULT_PORTFOLIO)
    explore = sub.add_parser("search-v15", help="Rotation-aware multi-start soft-collision search (CPU)")
    explore.add_argument("--start-n", type=int, default=5)
    explore.add_argument("--end-n", type=int, default=12)
    explore.add_argument("--starts", type=int, default=8)
    explore.add_argument("--iterations", type=int, default=2500)
    explore.add_argument("--seed", type=int, default=2026)
    explore.add_argument("--penalty", type=float, default=12.0)
    explore.add_argument("--refine", action="store_true")
    explore.add_argument("--portfolio", default=DEFAULT_PORTFOLIO)
    gpu = sub.add_parser("search-gpu", help="V1.6 TensorFlow batched GPU packing optimizer")
    gpu.add_argument("--start-n", type=int, default=5)
    gpu.add_argument("--end-n", type=int, default=12)
    gpu.add_argument("--batch", type=int, default=128)
    gpu.add_argument("--steps", type=int, default=2000)
    gpu.add_argument("--seed", type=int, default=2026)
    gpu.add_argument("--penalty", type=float, default=25.0)
    gpu.add_argument("--lr", type=float, default=0.015)
    gpu.add_argument("--check-every", type=int, default=100)
    gpu.add_argument("--noise", type=float, default=0.025)
    gpu.add_argument("--allow-cpu", action="store_true")
    gpu.add_argument("--portfolio", default=DEFAULT_PORTFOLIO)
    hybrid = sub.add_parser("search-hybrid", help="V1.7 GPU gradient + evolutionary packing search")
    hybrid.add_argument("--start-n", type=int, default=10)
    hybrid.add_argument("--end-n", type=int, default=12)
    hybrid.add_argument("--batch", type=int, default=128)
    hybrid.add_argument("--steps", type=int, default=3000)
    hybrid.add_argument("--seed", type=int, default=2026)
    hybrid.add_argument("--lr", type=float, default=0.012)
    hybrid.add_argument("--penalty", type=float, default=30.0)
    hybrid.add_argument("--check-every", type=int, default=100)
    hybrid.add_argument("--evolve-every", type=int, default=200)
    hybrid.add_argument("--mutation", type=float, default=0.08)
    hybrid.add_argument("--allow-cpu", action="store_true")
    hybrid.add_argument("--portfolio", default=DEFAULT_PORTFOLIO)
    repair = sub.add_parser("search-repair", help="V1.8 GPU hybrid plus CPU float64 SAT repair")
    repair.add_argument("--start-n",type=int,default=10)
    repair.add_argument("--end-n",type=int,default=12)
    repair.add_argument("--batch",type=int,default=128)
    repair.add_argument("--steps",type=int,default=3000)
    repair.add_argument("--seed",type=int,default=2026)
    repair.add_argument("--lr",type=float,default=0.012)
    repair.add_argument("--penalty",type=float,default=30.)
    repair.add_argument("--check-every",type=int,default=300)
    repair.add_argument("--evolve-every",type=int,default=200)
    repair.add_argument("--mutation",type=float,default=0.08)
    repair.add_argument("--repair-top",type=int,default=8)
    repair.add_argument("--repair-passes",type=int,default=3)
    repair.add_argument("--repair-maxiter",type=int,default=180)
    repair.add_argument("--allow-cpu",action="store_true")
    repair.add_argument("--portfolio",default=DEFAULT_PORTFOLIO)
    compact = sub.add_parser("search-compact", help="V1.9 GPU hybrid + repair-aware selection and compactness-capped multistart repair")
    compact.add_argument("--start-n",type=int,default=11)
    compact.add_argument("--end-n",type=int,default=12)
    compact.add_argument("--batch",type=int,default=128)
    compact.add_argument("--steps",type=int,default=3000)
    compact.add_argument("--seed",type=int,default=2026)
    compact.add_argument("--lr",type=float,default=.012)
    compact.add_argument("--penalty",type=float,default=30.)
    compact.add_argument("--check-every",type=int,default=300)
    compact.add_argument("--evolve-every",type=int,default=200)
    compact.add_argument("--mutation",type=float,default=.08)
    compact.add_argument("--repair-top",type=int,default=8)
    compact.add_argument("--repair-passes",type=int,default=3)
    compact.add_argument("--repair-maxiter",type=int,default=180)
    compact.add_argument("--repair-restarts",type=int,default=3)
    compact.add_argument("--repair-jitter",type=float,default=.012)
    compact.add_argument("--allow-cpu",action="store_true")
    compact.add_argument("--portfolio",default=DEFAULT_PORTFOLIO)
    sweep = sub.add_parser("search-portfolio", help="V2.0 wider-range compact GPU search with per-n score accounting")
    sweep.add_argument("--start-n", type=int, default=6)
    sweep.add_argument("--end-n", type=int, default=30)
    sweep.add_argument("--batch", type=int, default=128)
    sweep.add_argument("--steps", type=int, default=1500)
    sweep.add_argument("--seed", type=int, default=2026)
    sweep.add_argument("--lr", type=float, default=.012)
    sweep.add_argument("--penalty", type=float, default=30.)
    sweep.add_argument("--check-every", type=int, default=300)
    sweep.add_argument("--evolve-every", type=int, default=200)
    sweep.add_argument("--mutation", type=float, default=.08)
    sweep.add_argument("--repair-top", type=int, default=4)
    sweep.add_argument("--repair-passes", type=int, default=3)
    sweep.add_argument("--repair-maxiter", type=int, default=180)
    sweep.add_argument("--repair-restarts", type=int, default=2)
    sweep.add_argument("--repair-jitter", type=float, default=.012)
    sweep.add_argument("--skip-perfect-squares", action="store_true", default=False)
    sweep.add_argument("--allow-cpu", action="store_true")
    sweep.add_argument("--portfolio", default=DEFAULT_PORTFOLIO)
    sweep.add_argument("--output", default="outputs/reports/v20_sweep.csv")
    compare = sub.add_parser("portfolio-report", help="V2.0 portfolio contribution and grid savings report")
    compare.add_argument("--portfolio", default=DEFAULT_PORTFOLIO)
    compare.add_argument("--max-n", type=int, default=1000)
    compare.add_argument("--output", default="outputs/reports/portfolio_v20.csv")
    diagonal = sub.add_parser("search-diagonal", help="Independent 45-degree staircase/block enumeration; dry run by default")
    diagonal.add_argument("--start-n", type=int, default=2)
    diagonal.add_argument("--end-n", type=int, default=100)
    diagonal.add_argument("--max-corner", type=int, default=10)
    diagonal.add_argument("--clearance", type=float, default=1e-10)
    diagonal.add_argument("--apply", action="store_true", help="Save only strictly better validated candidates")
    diagonal.add_argument("--portfolio", default=DEFAULT_PORTFOLIO)
    diagonal.add_argument("--output", default="outputs/reports/diagonal_candidates.csv")
    propagate = sub.add_parser("search-propagation", help="V2.2 independent construction propagation (dry run by default)")
    propagate.add_argument("--start-n",type=int,default=2)
    propagate.add_argument("--end-n",type=int,default=100)
    propagate.add_argument("--remove-depth",type=int,default=3)
    propagate.add_argument("--extend-depth",type=int,default=3)
    propagate.add_argument("--beam",type=int,default=4)
    propagate.add_argument("--choices",type=int,default=16)
    propagate.add_argument("--apply",action="store_true")
    propagate.add_argument("--portfolio",default=DEFAULT_PORTFOLIO)
    propagate.add_argument("--output",default="outputs/reports/v22_propagation.csv")
    composition = sub.add_parser("search-composition", help="V2.3 independent two-block fault-line composition; dry run by default")
    composition.add_argument("--start-n", type=int, default=2)
    composition.add_argument("--end-n", type=int, default=1000)
    composition.add_argument("--max-block", type=int, default=80)
    composition.add_argument("--grid-widths", type=int, default=5)
    composition.add_argument("--apply", action="store_true")
    composition.add_argument("--portfolio", default=DEFAULT_PORTFOLIO)
    composition.add_argument("--output", default="outputs/reports/v23_composition.csv")
    slp = sub.add_parser("search-slp", help="V2.4.2 diagnostic sequential LP position/rotation refinement; dry run by default")
    slp.add_argument("--start-n",type=int,default=2)
    slp.add_argument("--end-n",type=int,default=100)
    slp.add_argument("--iterations",type=int,default=8)
    slp.add_argument("--trust",type=float,default=.04)
    slp.add_argument("--angle-trust",type=float,default=.01,help="Max angle change in radians per iteration")
    slp.add_argument("--no-rotation",action="store_true")
    slp.add_argument("--clearance",type=float,default=1e-8)
    slp.add_argument("--diagnostics",action="store_true",help="Print LP steps and exact geometry rejection reasons")
    slp.add_argument("--apply",action="store_true")
    slp.add_argument("--portfolio",default=DEFAULT_PORTFOLIO)
    slp.add_argument("--output",default="outputs/reports/v24_slp.csv")
    contact = sub.add_parser("search-contact", help="V2.5 multistart contact-aware nonlinear local optimization; dry run by default")
    contact.add_argument("--start-n",type=int,default=2)
    contact.add_argument("--end-n",type=int,default=50)
    contact.add_argument("--groups",type=int,default=12)
    contact.add_argument("--group-size",type=int,default=8)
    contact.add_argument("--restarts",type=int,default=2)
    contact.add_argument("--trust",type=float,default=.12)
    contact.add_argument("--angle-trust",type=float,default=.025)
    contact.add_argument("--no-rotation",action="store_true")
    contact.add_argument("--maxiter",type=int,default=80)
    contact.add_argument("--seed",type=int,default=25)
    contact.add_argument("--diagnostics",action="store_true")
    contact.add_argument("--apply",action="store_true")
    contact.add_argument("--portfolio",default=DEFAULT_PORTFOLIO)
    contact.add_argument("--output",default="outputs/reports/v25_contact.csv")
    feasible = sub.add_parser("search-feasible", help="V2.6 feasibility-first signed-contact nonlinear search; dry run by default")
    feasible.add_argument("--start-n",type=int,default=2)
    feasible.add_argument("--end-n",type=int,default=50)
    feasible.add_argument("--groups",type=int,default=12)
    feasible.add_argument("--group-size",type=int,default=8)
    feasible.add_argument("--restarts",type=int,default=2)
    feasible.add_argument("--trust",type=float,default=.12)
    feasible.add_argument("--angle-trust",type=float,default=.025)
    feasible.add_argument("--no-rotation",action="store_true")
    feasible.add_argument("--maxiter",type=int,default=80)
    feasible.add_argument("--seed",type=int,default=25)
    feasible.add_argument("--diagnostics",action="store_true")
    feasible.add_argument("--apply",action="store_true")
    feasible.add_argument("--portfolio",default=DEFAULT_PORTFOLIO)
    feasible.add_argument("--output",default="outputs/reports/v26_feasible.csv")
    repair = sub.add_parser("search-beam", help="V2.7 destroy/repair beam search; dry run by default")
    repair.add_argument("--start-n",type=int,default=10)
    repair.add_argument("--end-n",type=int,default=30)
    repair.add_argument("--groups",type=int,default=12)
    repair.add_argument("--remove-count",type=int,default=3)
    repair.add_argument("--beam-width",type=int,default=8)
    repair.add_argument("--candidates",type=int,default=60)
    repair.add_argument("--rotations",action="store_true")
    repair.add_argument("--polish",action="store_true")
    repair.add_argument("--seed",type=int,default=27)
    repair.add_argument("--diagnostics",action="store_true")
    repair.add_argument("--apply",action="store_true")
    repair.add_argument("--portfolio",default=DEFAULT_PORTFOLIO)
    repair.add_argument("--output",default="outputs/reports/v27_repair.csv")
    global_cmd = sub.add_parser("search-global", help="V2.8 independent complete-construction search; dry run by default")
    global_cmd.add_argument("--start-n",type=int,default=10)
    global_cmd.add_argument("--end-n",type=int,default=50)
    global_cmd.add_argument("--width-span",type=int,default=8)
    global_cmd.add_argument("--variants",type=int,default=4)
    global_cmd.add_argument("--clearance",type=float,default=1e-9)
    global_cmd.add_argument("--diagnostics",action="store_true")
    global_cmd.add_argument("--apply",action="store_true")
    global_cmd.add_argument("--portfolio",default=DEFAULT_PORTFOLIO)
    global_cmd.add_argument("--output",default="outputs/reports/v28_global.csv")
    squeeze_cmd = sub.add_parser("search-squeeze", help="V2.9 fast squeeze + neighbor transfer; dry run by default")
    squeeze_cmd.add_argument("--start-n",type=int,default=2)
    squeeze_cmd.add_argument("--end-n",type=int,default=1000)
    squeeze_cmd.add_argument("--time-per-n",type=float,default=30.)
    squeeze_cmd.add_argument("--passes",type=int,default=2)
    squeeze_cmd.add_argument("--order",choices=["asc","desc"],default="desc")
    squeeze_cmd.add_argument("--seeds",type=int,default=6,help="removal/insertion starts per neighbor")
    squeeze_cmd.add_argument("--workers",type=int,default=1)
    squeeze_cmd.add_argument("--seed",type=int,default=0)
    squeeze_cmd.add_argument("--no-monotone",dest="monotone",action="store_false")
    squeeze_cmd.add_argument("--verbose",action="store_true")
    squeeze_cmd.add_argument("--apply",action="store_true")
    squeeze_cmd.add_argument("--portfolio",default=DEFAULT_PORTFOLIO)
    squeeze_cmd.add_argument("--output",default="outputs/reports/v29_squeeze.csv")
    gate = sub.add_parser("gate", help="V2.24 final GREEN/RED check of a submission CSV before upload (format, all 1000 puzzles, official metric on strings and float64, total vs --best); never submits")
    gate.add_argument("--input",required=True)
    gate.add_argument("--metric",default="metric/kaggle_metric.py")
    gate.add_argument("--best",type=float,default=None,help="your best score so far: RED unless the file beats it")
    gate.add_argument("--out",default="outputs/gate-out")
    gate.add_argument("--workers",type=int,default=15)
    gate.add_argument("--n-max",type=int,default=1000,help=argparse.SUPPRESS)
    cert = sub.add_parser("certify", help="Check a submission CSV with Kaggle's official metric file (needs mpmath)")
    cert.add_argument("--metric",required=True,help="path to the official metric .py")
    cert.add_argument("--input",default="outputs/submissions/submission.csv")
    cert.add_argument("--workers",type=int,default=4)
    cert.add_argument("--fix",action="store_true",help="retry rejected puzzles with larger dilation; write --output")
    cert.add_argument("--output",default="outputs/submissions/submission_certified.csv")
    cert.add_argument("--report",default="outputs/reports/certify.csv")
    isvg = sub.add_parser("import-svg", help="Import Ellsworth catalog SVGs (square-<n>.svg); dry run by default")
    isvg.add_argument("--input-dir",required=True)
    isvg.add_argument("--gap",type=float,default=1e-9,help="relative dilation so contacts become certifiable")
    isvg.add_argument("--apply",action="store_true")
    isvg.add_argument("--portfolio",default=DEFAULT_PORTFOLIO)
    ext = sub.add_parser("search-extend", help="V2.11 L-extension of non-integer packings with grid strips; dry run by default")
    ext.add_argument("--rounds",type=int,default=3)
    ext.add_argument("--verbose",action="store_true")
    ext.add_argument("--apply",action="store_true")
    ext.add_argument("--portfolio",default=DEFAULT_PORTFOLIO)
    itxt = sub.add_parser("import-txt", help="Import Couzo square-packing n<N>.txt files; dry run by default")
    itxt.add_argument("--input-dir",required=True)
    itxt.add_argument("--recursive",action="store_true",help="also search subfolders")
    itxt.add_argument("--gap",type=float,default=1e-9,help="relative dilation so contacts become certifiable")
    itxt.add_argument("--verbose",action="store_true")
    itxt.add_argument("--apply",action="store_true")
    itxt.add_argument("--portfolio",default=DEFAULT_PORTFOLIO)
    icert = sub.add_parser("import-cert", help="Import exact rational n<N>.cert witnesses (x y tan(theta/2)); dry run by default")
    icert.add_argument("--input-dir",required=True)
    icert.add_argument("--recursive",action="store_true",help="also search subfolders")
    icert.add_argument("--gap",type=float,default=1e-9,help="relative dilation so contacts become certifiable")
    icert.add_argument("--verbose",action="store_true")
    icert.add_argument("--apply",action="store_true")
    icert.add_argument("--portfolio",default=DEFAULT_PORTFOLIO)
    iyaml = sub.add_parser("import-yaml", help="Import Witness/v2 YAML files (jlevy n-NNN.yaml, BuddenPing pingyou-nNNN-rational.yaml); dry run by default")
    iyaml.add_argument("--input-dir",required=True)
    iyaml.add_argument("--recursive",action="store_true",help="also search subfolders")
    iyaml.add_argument("--gap",type=float,default=1e-9,help="relative dilation so contacts become certifiable")
    iyaml.add_argument("--verbose",action="store_true")
    iyaml.add_argument("--apply",action="store_true")
    iyaml.add_argument("--portfolio",default=DEFAULT_PORTFOLIO)
    inpz = sub.add_parser("import-npz", help="Import Living Atlas nNNN.npz packings (arrays xy, th, L); dry run by default")
    inpz.add_argument("--input-dir",required=True)
    inpz.add_argument("--recursive",action="store_true",help="also search subfolders")
    inpz.add_argument("--gap",type=float,default=1e-9,help="relative dilation so contacts become certifiable")
    inpz.add_argument("--verbose",action="store_true")
    inpz.add_argument("--apply",action="store_true")
    inpz.add_argument("--portfolio",default=DEFAULT_PORTFOLIO)
    basin = sub.add_parser("search-basin", help="V2.15 GPU/CPU basin hopping on chosen puzzles; dry run unless --apply")
    basin.add_argument("--n",help="puzzle or comma list, e.g. 335 or 335,644,696")
    basin.add_argument("--top-gaps",type=int,default=0,help="the K puzzles furthest behind the best known")
    basin.add_argument("--minutes",type=float,default=10.,help="time budget per puzzle")
    basin.add_argument("--backend",choices=["gpu","cpu"],default="gpu")
    basin.add_argument("--precision",type=int,choices=[32,64],default=32,help="GPU float precision: 32 (about 7 significant digits, fastest) or 64 (about 16 digits, slower; see search-basin --self-test --precision 64)")
    basin.add_argument("--batch",type=int,default=256,help="copies relaxed together on the GPU")
    basin.add_argument("--polish",type=int,default=15,help="lowest-energy copies polished on the CPU each round")
    basin.add_argument("--steps",type=int,default=1500,help="Adam steps per GPU relax")
    basin.add_argument("--workers",type=int,default=15)
    basin.add_argument("--seed",type=int,default=0)
    basin.add_argument("--self-test",action="store_true",help="check TensorFlow, the GPU and the GPU math, then exit")
    basin.add_argument("--apply",action="store_true")
    basin.add_argument("--portfolio",default=DEFAULT_PORTFOLIO)
    basin.add_argument("--output",default="outputs/reports/basin.csv")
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
    gal.add_argument("--portfolio",default=DEFAULT_PORTFOLIO)
    gal.add_argument("--output-dir",default="outputs/gallery")
    gal.add_argument("--dpi",type=int,default=110)
    gal.add_argument("--workers",type=int,default=15)
    rf = sub.add_parser("search-refill", help="V2.26 change the tilted core (turn to rational slopes, insert, grow, taper, shift), refill the upright squares exactly (wall grids + staircase positions flush to the core, max independent set MILP), then relax and LP (after Deotte's FTMC + MILP refill notebook); dry run unless --apply")
    rf.add_argument("--n",required=True,help="puzzles, e.g. 491 or 405,407 or 400-500")
    rf.add_argument("--minutes",type=float,default=15.,help="per puzzle")
    rf.add_argument("--batch",type=int,default=64,help="starts per round (each one change + one refill on a CPU worker)")
    rf.add_argument("--kinds",default=None,help="core changes and weights, e.g. reangle_small:3,taper:2,grow_taper:2 (default: all; see README)")
    rf.add_argument("--upright-tol",default="0.5",help="squares turned less than this many degrees are stripped and refilled as upright; a comma list is sampled per start, e.g. 0.5,0.001")
    rf.add_argument("--fill-slack",type=float,default=0.02,help="refill in a box up to this much larger than your side (random per start); the relax then squeezes it below your side")
    rf.add_argument("--fill-seconds",type=float,default=10.,help="time limit of the MILP part of one refill")
    rf.add_argument("--gap",type=float,default=1e-5,help="refill and relax at your side minus this")
    rf.add_argument("--loosen",type=float,default=0.025,help="loosen-then-squeeze margin for the relax (0 = off)")
    rf.add_argument("--backend",choices=["gpu","cpu"],default="gpu")
    rf.add_argument("--precision",type=int,choices=[32,64],default=64)
    rf.add_argument("--steps",type=int,default=1500)
    rf.add_argument("--lr-start",type=float,default=0.01)
    rf.add_argument("--lr-end",type=float,default=1e-8)
    rf.add_argument("--lp-finish",type=int,default=12,help="lowest-energy starts per round that get the exact LP")
    rf.add_argument("--lp-turn-seconds",type=float,default=60.)
    rf.add_argument("--keep-going",action="store_true",help="after an improvement, keep searching for the rest of --minutes")
    rf.add_argument("--job-limit",type=float,default=300.,help="seconds one refill or LP job may run before the workers restart (the rest of that round is dropped)")
    rf.add_argument("--max-milp",type=int,default=2000,help="largest number of undecided upright candidates given to the exact MILP; more use a greedy fill")
    rf.add_argument("--workers",type=int,default=15)
    rf.add_argument("--seed",type=int,default=0)
    rf.add_argument("--log-every",type=int,default=1)
    rf.add_argument("--apply",action="store_true")
    rf.add_argument("--portfolio",default=DEFAULT_PORTFOLIO)
    rf.add_argument("--output",default="outputs/search_refill.csv")
    ga = sub.add_parser("search-ga", help="V2.25 island genetic algorithm (Cottaar's Santa 2025 winner, as carried to squares by grennwolf): islands at their own box sides, one weighted move per child, diagonal-mirror islands, GPU relax, exact LP; dry run unless --apply")
    ga.add_argument("--n",required=True,help="puzzles, e.g. 412 or 405,412,491 or 400-500")
    ga.add_argument("--minutes",type=float,default=20.,help="per puzzle")
    ga.add_argument("--islands",type=int,default=8)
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
    ga.add_argument("--backend",choices=["gpu","cpu"],default="gpu")
    ga.add_argument("--precision",type=int,choices=[32,64],default=64)
    ga.add_argument("--steps",type=int,default=1500,help="Adam steps per generation (V2.26.2: 1500; at 300 a box 2e-4 smaller relaxes to the same energy as yours on large puzzles)")
    ga.add_argument("--lr-start",type=float,default=0.005)
    ga.add_argument("--lr-end",type=float,default=1e-9)
    ga.add_argument("--lp-turn-seconds",type=float,default=60.,help="polish-angles' angle turns on a find (0 = off)")
    ga.add_argument("--job-limit",type=float,default=180.)
    ga.add_argument("--workers",type=int,default=15)
    ga.add_argument("--seed",type=int,default=0)
    ga.add_argument("--log-every",type=int,default=10)
    ga.add_argument("--frames",default=None,help="save images to this folder: <folder>\\<output name>\\n<N>\\, every --frames-every generations and at each improvement")
    ga.add_argument("--frames-every",type=int,default=10,help="generations between saved images")
    ga.add_argument("--apply",action="store_true")
    ga.add_argument("--portfolio",default=DEFAULT_PORTFOLIO)
    ga.add_argument("--output",default="outputs/search_ga.csv")
    inh = sub.add_parser("search-inherit", help="V2.22 build n from a packing of n+k with k squares removed and nearby tilted squares straightened (Ellsworth's recipe), then relax and finish exactly; dry run unless --apply")
    inh.add_argument("--n",required=True,help="puzzles, e.g. 491 or 405,407,491 or 400-500")
    inh.add_argument("--from",dest="from_k",default="1,2",help="parents n+k for these k (e.g. 1 or 1,2,3)")
    inh.add_argument("--straighten",type=int,default=4,help="turn up to this many tilted squares near the removed ones back upright (0 = none)")
    inh.add_argument("--donors",nargs="*",default=None,help="also use the n+k packings in these submission CSVs / folders as parents")
    inh.add_argument("--minutes",type=float,default=10.)
    inh.add_argument("--gap",type=float,default=1e-5)
    inh.add_argument("--loosen",type=float,default=0.0,help="V2.25 loosen-then-squeeze: relax first in a box this much larger, then at side + loosen/5, then at the target (GPU backend; e.g. 0.025; 0 = off)")
    inh.add_argument("--backend",choices=["gpu","cpu"],default="gpu")
    inh.add_argument("--precision",type=int,choices=[32,64],default=64)
    inh.add_argument("--batch",type=int,default=128,help="starts per round")
    inh.add_argument("--steps",type=int,default=3000)
    inh.add_argument("--lr-start",type=float,default=0.02)
    inh.add_argument("--lr-end",type=float,default=1e-9)
    inh.add_argument("--polish",type=int,default=15)
    inh.add_argument("--lp-finish",type=int,default=8)
    inh.add_argument("--lp-turn",type=int,default=2)
    inh.add_argument("--lp-turn-seconds",type=float,default=60.)
    inh.add_argument("--lp-turn-within",type=float,default=1e-3)
    inh.add_argument("--keep-going",action="store_true",help="after an improvement, keep searching for the rest of --minutes and keep the best")
    inh.add_argument("--job-limit",type=float,default=180.)
    inh.add_argument("--squeeze-seconds",type=float,default=20.)
    inh.add_argument("--workers",type=int,default=15)
    inh.add_argument("--seed",type=int,default=0)
    inh.add_argument("--log-every",type=int,default=3)
    inh.add_argument("--apply",action="store_true")
    inh.add_argument("--portfolio",default=DEFAULT_PORTFOLIO)
    inh.add_argument("--output",default="outputs/reports/inherit.csv")
    spl = sub.add_parser("search-splice", help="V2.21 combine your packing of each n with other packings of the same n (donors): copy across the regions where they differ, relax, polish; dry run unless --apply")
    spl.add_argument("--donors",nargs="+",required=True,help="submission CSVs and/or folders (of CSVs, Living Atlas nNNN.npz, or search-insert near-misses)")
    spl.add_argument("--n",default="400-1000",help="puzzles, e.g. 400-1000 or 556,601")
    spl.add_argument("--minutes",type=float,default=3.,help="time per puzzle")
    spl.add_argument("--gap",type=float,default=1e-5,help="relax at the current side minus this")
    spl.add_argument("--loosen",type=float,default=0.0,help="V2.25 loosen-then-squeeze: relax first in a box this much larger, then at side + loosen/5, then at the target (GPU backend; e.g. 0.025; 0 = off)")
    spl.add_argument("--backend",choices=["gpu","cpu"],default="gpu")
    spl.add_argument("--precision",type=int,choices=[32,64],default=64)
    spl.add_argument("--batch",type=int,default=64,help="splices relaxed together per round")
    spl.add_argument("--steps",type=int,default=3000)
    spl.add_argument("--lr-start",type=float,default=0.01,help="Adam learning rate at the start (small: splices start close to valid)")
    spl.add_argument("--lr-end",type=float,default=1e-9)
    spl.add_argument("--jitter",type=float,default=1e-3,help="noise on positions from the second round on")
    spl.add_argument("--polish",type=int,default=15)
    spl.add_argument("--lp-finish",type=int,default=8,help="exact fixed-angle LP on this many lowest-energy splices per round")
    spl.add_argument("--max-windows",type=int,default=64)
    spl.add_argument("--max-cuts",type=int,default=6)
    spl.add_argument("--keep-going",action="store_true",help="after an improvement, keep splicing for the rest of --minutes and keep the best")
    spl.add_argument("--job-limit",type=float,default=180.)
    spl.add_argument("--squeeze-seconds",type=float,default=20.)
    spl.add_argument("--workers",type=int,default=15)
    spl.add_argument("--seed",type=int,default=0)
    spl.add_argument("--log-every",type=int,default=5)
    spl.add_argument("--apply",action="store_true")
    spl.add_argument("--portfolio",default=DEFAULT_PORTFOLIO)
    spl.add_argument("--output",default="outputs/reports/splice.csv")
    ins = sub.add_parser("search-insert", help="V2.20 add one square at a time to the best packing of each band, at a side just under the grid; dry run unless --apply")
    ins.add_argument("--bands",default=None,help="box sides m to work on, e.g. 30 or 25-31 or 20,25,30 (default 32 down to 13)")
    ins.add_argument("--n",default=None,help="instead of bands: these puzzles, each built from the saved n-1 (e.g. 876 or 876-880)")
    ins.add_argument("--list",action="store_true",help="print each band's frontier and next target, then exit")
    ins.add_argument("--gap",type=float,default=1e-3,help="target side = current side of n minus this")
    ins.add_argument("--minutes",type=float,default=10.,help="time allowed to fit each new square")
    ins.add_argument("--max-adds",type=int,default=100,help="most squares added per band")
    ins.add_argument("--loosen",type=float,default=0.0,help="V2.25 loosen-then-squeeze: relax first in a box this much larger, then at side + loosen/5, then at the target (GPU backend; e.g. 0.025; 0 = off)")
    ins.add_argument("--backend",choices=["gpu","cpu"],default="gpu")
    ins.add_argument("--precision",type=int,choices=[32,64],default=32,help="GPU float precision: 32 (about 7 significant digits, fastest) or 64 (about 16 digits, slower; see search-basin --self-test --precision 64)")
    ins.add_argument("--batch",type=int,default=128,help="copies relaxed together on the GPU")
    ins.add_argument("--polish",type=int,default=15,help="lowest-energy copies polished on the CPU each round")
    ins.add_argument("--steps",type=int,default=2000,help="Adam steps per GPU relax")
    ins.add_argument("--squeeze-seconds",type=float,default=30.,help="side squeeze after each successful insert")
    ins.add_argument("--workers",type=int,default=15)
    ins.add_argument("--seed",type=int,default=0)
    ins.add_argument("--log-every",type=int,default=5,help="print a progress line every K rounds")
    ins.add_argument("--apply",action="store_true")
    ins.add_argument("--portfolio",default=DEFAULT_PORTFOLIO)
    ins.add_argument("--output",default="outputs/reports/insert.csv")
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
    band.add_argument("--workers",type=int,default=15)
    band.add_argument("--seed",type=int,default=0)
    band.add_argument("--watch",action="store_true",help="live window: saved best (left) and the newest layout (right)")
    band.add_argument("--watch-frames",default=None,help="also save each frame as a PNG in this folder")
    band.add_argument("--lp-seconds",type=float,default=0.,help="angle-class LP polish per valid layout (0 = translation LP only)")
    band.add_argument("--apply",action="store_true")
    band.add_argument("--portfolio",default=DEFAULT_PORTFOLIO)
    band.add_argument("--output",default="outputs/reports/band.csv")
    pol = sub.add_parser("polish-angles", help="V2.19 exact fixed-angle LP plus angle-class trials on saved packings; dry run unless --apply")
    pol.add_argument("--n",help="puzzle, comma list or range, e.g. 335, 335,592 or 330-1000")
    pol.add_argument("--top-gaps",type=int,default=0)
    pol.add_argument("--seeds",type=int,default=0)
    pol.add_argument("--all",action="store_true",help="every saved non-square puzzle")
    pol.add_argument("--minutes",type=float,default=5.)
    pol.add_argument("--workers",type=int,default=15)
    pol.add_argument("--seed",type=int,default=0)
    pol.add_argument("--margin",type=float,default=1e-9,help="minimum gap the LP keeps between squares; below 1e-9 the solver tolerance (1e-10) makes more results invalid")
    pol.add_argument("--deltas",default=None,help="angle turns to try, radians, largest first, e.g. 1e-2,2e-3,5e-4,1e-4,2e-5")
    pol.add_argument("--bin-deg",type=float,default=None,help="angle-class bin size in degrees (default 0.5)")
    pol.add_argument("--trust",type=float,default=None,help="how far a square may move in one LP step (default 0.25)")
    pol.add_argument("--hang-limit",type=float,default=None,help="minutes after which a puzzle still running is stopped and skipped (default 2 x --minutes + 2)")
    pol.add_argument("--single-upright",action="store_true",help="also turn upright squares next to tilted ones, one at a time")
    pol.add_argument("--apply",action="store_true")
    pol.add_argument("--portfolio",default=DEFAULT_PORTFOLIO)
    pol.add_argument("--output",default="outputs/reports/polish_angles.csv")
    args = parser.parse_args()
    if args.cmd == "polish-angles":
        from squarepak.optimizers.polish_run import run as run_polish
        run_polish(args)
        return
    if args.cmd == "search-band":
        from squarepak.optimizers.band_run import run as run_band
        run_band(args)
        return
    if args.cmd == "gate":
        from squarepak.gate import run as run_gate
        run_gate(args)
        return
    if args.cmd == "gallery":
        from squarepak.visualization.gallery import run as run_gallery
        run_gallery(args)
        return
    if args.cmd == "search-refill":
        from squarepak.optimizers.refill import run as run_refill
        run_refill(args)
        return
    if args.cmd == "search-ga":
        from squarepak.optimizers.ga import run as run_ga
        run_ga(args)
        return
    if args.cmd == "search-inherit":
        from squarepak.optimizers.inherit import run as run_inherit
        run_inherit(args)
        return
    if args.cmd == "search-splice":
        from squarepak.optimizers.splice import run as run_splice
        run_splice(args)
        return
    if args.cmd == "search-insert":
        from squarepak.optimizers.insert import run as run_insert
        run_insert(args)
        return
    if args.cmd == "search-basin":
        from squarepak.optimizers.basin import run as run_basin
        run_basin(args)
        return
    if args.cmd == "import-npz":
        from squarepak.importers.txt_import import run_npz
        run_npz(args)
        return
    if args.cmd == "import-yaml":
        from squarepak.importers.txt_import import run_yaml
        run_yaml(args)
        return
    if args.cmd == "import-cert":
        from squarepak.importers.txt_import import run_cert
        run_cert(args)
        return
    if args.cmd == "import-txt":
        from squarepak.importers.txt_import import run as run_import_txt
        run_import_txt(args)
        return
    if args.cmd == "search-extend":
        from squarepak.extend_run import run as run_extend
        run_extend(args)
        return
    if args.cmd == "import-svg":
        from squarepak.importers.svg_import import run as run_import_svg
        run_import_svg(args)
        return
    if args.cmd == "certify":
        from squarepak.certify import run as run_certify
        run_certify(args)
        return
    if args.cmd == "search-squeeze":
        from squarepak.squeeze_run import run as run_squeeze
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
        import csv, math, time
        from squarepak.packing.diagonal import enumerate_shapes, construct
        from squarepak.scoring import grid_contribution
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
        import csv, math, time
        from squarepak.packing.global_v28 import search_global
        from squarepak.geometry.core import enclosing_side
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
        import csv, math, time
        from squarepak.optimizers.contact_v25 import refine_contact
        from squarepak.geometry.core import enclosing_side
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
        import csv, math, time
        from squarepak.optimizers.destroy_repair_v27 import refine_repair
        from squarepak.geometry.core import enclosing_side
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
        import csv, math, time
        from squarepak.optimizers.contact_v26 import refine_feasible
        from squarepak.geometry.core import enclosing_side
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
        import csv, math, time
        from squarepak.optimizers.slp_v24 import refine_slp
        from squarepak.geometry.core import enclosing_side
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
        import csv, math, time
        from squarepak.packing.composition import best_candidate
        from squarepak.geometry.core import enclosing_side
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
        import csv, math
        from squarepak.packing.propagation import proposals
        from squarepak.scoring import contribution, grid_contribution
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
        from squarepak.scoring import contribution,grid_contribution
        import csv, math, time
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
        from squarepak.importers.csv_import import run_csv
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
