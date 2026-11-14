import argparse
from pathlib import Path
from squarepak.compute import device_info
from squarepak.packing.grid import grid
from squarepak.portfolio.store import save_best,load_portfolio
from squarepak.validation.checks import validate
from squarepak.scoring import total_score
from squarepak.optimizers.anneal import anneal
from squarepak.submission import export_csv
from squarepak.visualization.plot import save_plot

DEFAULT_PORTFOLIO='outputs/portfolio'

def main():
    '''

    :return:
    '''
    parser=argparse.ArgumentParser(prog='squarepak')
    sub=parser.add_subparsers(dest='cmd',required=True)
    sub.add_parser('doctor')
    baseline=sub.add_parser('baseline');baseline.add_argument('--max-n',type=int,default=1000);baseline.add_argument('--portfolio',default=DEFAULT_PORTFOLIO)
    score=sub.add_parser('score');score.add_argument('--portfolio',default=DEFAULT_PORTFOLIO);score.add_argument('--max-n',type=int,default=1000)
    optimize=sub.add_parser('optimize');optimize.add_argument('--n',type=int,required=True);optimize.add_argument('--iterations',type=int,default=3000);optimize.add_argument('--seed',type=int,default=42);optimize.add_argument('--portfolio',default=DEFAULT_PORTFOLIO)
    plot=sub.add_parser('plot');plot.add_argument('--n',type=int,required=True);plot.add_argument('--portfolio',default=DEFAULT_PORTFOLIO);plot.add_argument('--output',default='outputs/packing.png')
    export=sub.add_parser('export');export.add_argument('--portfolio',default=DEFAULT_PORTFOLIO);export.add_argument('--output',default='outputs/submissions/provisional_submission.csv')
    args=parser.parse_args()
    if args.cmd=='doctor':
        print(device_info());print('NOTE: GPU detected only; V1 baseline and annealer run on CPU')
    elif args.cmd=='baseline':
        for n in range(1,args.max_n+1):
            save_best(grid(n),args.portfolio)
        print(f'Generated baseline for n=1..{args.max_n} in {args.portfolio}')
    elif args.cmd=='score':
        ps=load_portfolio(args.portfolio)
        for n,p in ps.items():
            check=validate(p)
            if not check.valid:raise ValueError(f'Invalid n={n}: {check.issues}')
        print(f'Portfolio score (illustrative normalized-side objective): {total_score(ps,max_n=args.max_n):.9f}')
    elif args.cmd=='optimize':
        ps=load_portfolio(args.portfolio)
        start=ps.get(args.n,grid(args.n))
        best=anneal(start,args.iterations,args.seed)
        changed=save_best(best,args.portfolio)
        print(f'n={args.n}: L={validate(best).side:.12f}; portfolio improved={changed}')
    elif args.cmd=='plot':
        ps=load_portfolio(args.portfolio);p=ps.get(args.n,grid(args.n))
        Path(args.output).parent.mkdir(parents=True,exist_ok=True)
        save_plot(p,args.output);print(args.output)
    elif args.cmd=='export':
        print('WARNING: PROVISIONAL schema. Verify against official Kaggle sample submission before upload.')
        print(f'Exported {export_csv(load_portfolio(args.portfolio),args.output)} rows to {args.output}')

if __name__=='__main__':main()
