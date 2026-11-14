import argparse
from pathlib import Path
from squarepak.compute import device_info
from squarepak.packing.grid import grid
from squarepak.portfolio.store import save_best, load_portfolio
from squarepak.validation.checks import validate
from squarepak.scoring import total_score
from squarepak.optimizers.anneal import anneal
from squarepak.optimizers.slp import refine_translations
from squarepak.importers.csv_import import import_csv
from squarepak.submission import export_csv, audit_csv
from squarepak.visualization.plot import save_plot

DEFAULT_PORTFOLIO = "outputs/portfolio"

def main():
    parser = argparse.ArgumentParser(prog="squarepak")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor")
    baseline = sub.add_parser("baseline"); baseline.add_argument("--max-n",type=int,default=1000); baseline.add_argument("--portfolio",default=DEFAULT_PORTFOLIO)
    score = sub.add_parser("score"); score.add_argument("--portfolio",default=DEFAULT_PORTFOLIO); score.add_argument("--max-n",type=int,default=1000)
    optimize = sub.add_parser("optimize"); optimize.add_argument("--n",type=int,required=True); optimize.add_argument("--iterations",type=int,default=3000); optimize.add_argument("--seed",type=int,default=42); optimize.add_argument("--portfolio",default=DEFAULT_PORTFOLIO)
    lp = sub.add_parser("refine-lp"); lp.add_argument("--n",type=int,required=True); lp.add_argument("--portfolio",default=DEFAULT_PORTFOLIO)
    importer = sub.add_parser("import-csv"); importer.add_argument("--input",required=True); importer.add_argument("--portfolio",default=DEFAULT_PORTFOLIO)
    plot = sub.add_parser("plot"); plot.add_argument("--n",type=int,required=True); plot.add_argument("--portfolio",default=DEFAULT_PORTFOLIO); plot.add_argument("--output",default="outputs/packing.png")
    export = sub.add_parser("export"); export.add_argument("--portfolio",default=DEFAULT_PORTFOLIO); export.add_argument("--output",default="outputs/submissions/submission.csv"); export.add_argument("--all",action="store_true")
    audit = sub.add_parser("audit"); audit.add_argument("--input",required=True)
    args = parser.parse_args()
    if args.cmd == "doctor":
        print(device_info()); print("NOTE: V1.1 optimizer is CPU; TensorFlow GPU detected for future acceleration")
    elif args.cmd == "baseline":
        for n in range(1,args.max_n+1): save_best(grid(n),args.portfolio)
        print(f"Generated baseline for n=1..{args.max_n} in {args.portfolio}")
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
    elif args.cmd == "import-csv":
        count,improved=import_csv(args.input,args.portfolio)
        print(f"Imported {count} puzzles; improved {improved} portfolio entries")
    elif args.cmd == "plot":
        ps=load_portfolio(args.portfolio); p=ps.get(args.n,grid(args.n))
        Path(args.output).parent.mkdir(parents=True,exist_ok=True)
        save_plot(p,args.output); print(args.output)
    elif args.cmd == "export":
        count=export_csv(load_portfolio(args.portfolio),args.output,only_improved=not args.all)
        print(f"Exported {count} rows to {args.output}; run official Kaggle metric before uploading")
    elif args.cmd == "audit":
        puzzles,rows=audit_csv(args.input)
        print(f"Local float64 audit PASSED: {puzzles} puzzles, {rows} rows; NOT official certification")

if __name__ == "__main__": main()
