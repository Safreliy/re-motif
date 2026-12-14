"""Repeat the three mechanism checks on the first support of two validation tasks."""
from argparse import ArgumentParser, Namespace
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from diagnostics import run
from diagnostics_audit import audit


def main(args):
    args.output.mkdir(parents=True,exist_ok=True)
    if args.partial:
        args.partial.mkdir(parents=True,exist_ok=True)
    futures=[]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for task in ("c10","c11"):
            for method in args.methods:
                stem=f"{method}_{task}"
                path=args.raw/(stem+"_100_0_0.pt")
                assert path.is_file(),path
                futures.append(pool.submit(run,Namespace(
                    pt=path,task=task,output=args.output/(stem+".json"),
                    c100=args.c100,splits=args.splits,threads=args.threads,
                    hard_checkpoint=args.partial/(stem+".json") if args.partial else None)))
        for job in futures:
            job.result()
    audit(args.output,args.raw,args.methods)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("raw",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--methods",nargs="+",default=["static","local"])
    parser.add_argument("--c100",type=Path,required=True)
    parser.add_argument("--splits",type=Path,default=Path("docs/mosaic5/splits.json"))
    parser.add_argument("--jobs",type=int,default=2)
    parser.add_argument("--threads",type=int,default=1)
    parser.add_argument("--partial",type=Path)
    main(parser.parse_args())
