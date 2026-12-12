"""Run a redesigned experiment from the project or from the SGLang environment."""
import argparse
import subprocess
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent


def launch(script, args, python=sys.executable):
    subprocess.run([str(python), '-B', str(HERE / script), *map(str,args)], check=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    tasks=parser.add_subparsers(dest='task',required=True)
    theory=tasks.add_parser('T1',help='independent page grid, CP-SAT and prefix checks')
    theory.add_argument('--cp-python',type=Path,default=Path(sys.executable),help='Python with OR-Tools')
    theory.add_argument('--workers',type=int,default=3)
    tasks.add_parser('T2',help='same-work scaling and complete-planner timings')
    paired=tasks.add_parser('P1-P2',help='paired comparisons and ablations from the same closed-loop runs')
    paired.add_argument('--dataset',nargs='+',choices=('lmcache','freeinference','tracelab'),
                        default=['lmcache','freeinference','tracelab'])
    paired.add_argument('--workers',type=int,default=1)
    paired.add_argument('--out',type=Path,default=HERE/'cpu/results/refresh',
                        help='Parent of per-dataset results. The first-round cells remain separate.')
    for name,help_text in [('P3a','HiCacheFile calibration or physical replay'),('P3b','native SGLang single-GPU run')]:
        p=tasks.add_parser(name,help=help_text)
        p.add_argument('backend_args',nargs=argparse.REMAINDER,help='backend phase and options; use the backend script for detailed help')
    args=parser.parse_args()
    if args.task=='T1':
        launch('theory/grid.py',['--workers',args.workers])
        launch('theory/validate.py',[],args.cp_python)
        sys.path.insert(0,str(HERE.parent/'prefix-study'))
        import check_workloads
        check_workloads.OUTPUT=HERE/'theory/results/t1_incremental_workloads.json'
        check_workloads.main()
    elif args.task=='T2':
        launch('theory/scaling.py',[])
    elif args.task=='P1-P2':
        for dataset in args.dataset:
            launch('cpu/run.py',['--data',HERE/'data'/(dataset+'.json.gz'),
                                 '--out',args.out/dataset,'--workers',args.workers])
    elif args.task=='P3a' and args.backend_args[:1]==['refresh']:
        launch('resource/refresh_probe.py',args.backend_args[1:])
    else:
        backend='resource/replay.py' if args.task=='P3a' else 'gpu/run.py'
        launch(backend,args.backend_args or ['--help'])


if __name__=='__main__':
    main()
