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
    importer = sub.add_parser("import-csv"); importer.add_argument("--input",required=True); importer.add_argument("--portfolio",default=DEFAULT_PORTFOLIO)
    plot = sub.add_parser("plot"); plot.add_argument("--n",type=int,required=True); plot.add_argument("--portfolio",default=DEFAULT_PORTFOLIO); plot.add_argument("--output",default="outputs/packing.png")
    export = sub.add_parser("export"); export.add_argument("--portfolio",default=DEFAULT_PORTFOLIO); export.add_argument("--output",default="outputs/submissions/submission.csv"); export.add_argument("--all",action="store_true")
    audit = sub.add_parser("audit"); audit.add_argument("--input",required=True)
    discover_cmd = sub.add_parser("discover", help="Independent multi-start constructive search")
    discover_cmd.add_argument("--start-n", type=int, default=2)
    discover_cmd.add_argument("--end-n", type=int, default=20)
    discover_cmd.add_argument("--trials", type=int, default=100)
    discover_cmd.add_argument("--seed", type=int, default=42)
    discover_cmd.add_argument("--lp", action="store_true")
    discover_cmd.add_argument("--portfolio", default=DEFAULT_PORTFOLIO)
    args = parser.parse_args()
    if args.cmd == "doctor":
        print(device_info()); print("NOTE: Independent discovery and LP are CPU; TensorFlow GPU detected but not used for optimization")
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
