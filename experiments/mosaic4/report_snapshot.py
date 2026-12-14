"""Build a clean four-commit snapshot. No worktree or branch modifications."""
import argparse
import json
from pathlib import Path
import subprocess


def git(*args):
    return subprocess.check_output(["git",*args],text=True).strip()


def unpack(dest,sha,*paths):
    with subprocess.Popen(["git","archive",sha,"--",*paths],stdout=subprocess.PIPE) as process:
        subprocess.run(["tar","-xf","-","-C",dest],stdin=process.stdout,check=True)
        if process.wait():
            raise RuntimeError("git archive failed")


def extract(out,revs):
    heads=[git("rev-parse","--verify",rev+"^{commit}") for rev in revs]
    base=git("merge-base","--octopus",*heads)
    if base!=git("rev-parse","6fadb5c"):
        raise ValueError(f"Unexpected common base {base}")
    files=set()
    grouped={}
    paths=("experiments/mosaic4","docs/mosaic4","REPORT-MOSAIC-4.html")
    for sha in heads:
        changes=git("diff","--name-status","--no-renames",base,sha).splitlines()
        names=set()
        for change in changes:
            status,name=change.split("\t")
            if status!="A" or not (name.startswith(("experiments/mosaic4/","docs/mosaic4/")) or name==paths[-1]):
                raise ValueError(change)
            names.add(name)
        if not names or names & files:
            raise ValueError(f"Empty or overlapping contribution {sha}: {names & files}")
        files.update(names)
        grouped[sha]=[path for path in paths if any(name==path or name.startswith(path+"/") for name in names)]
    out.mkdir(parents=True,exist_ok=False)
    unpack(out,base)
    for sha,prefix in grouped.items():
        unpack(out,sha,*prefix)
    actual={str(f.relative_to(out)) for name in paths[:2] for f in (out/name).rglob("*") if f.is_file()}
    if (out/paths[-1]).is_file():
        actual.add(paths[-1])
    if files!=actual:
        raise ValueError(sorted(files ^ actual)[:5])
    print(json.dumps(dict(base=base,heads=heads,count=len(files),overlap=[]),indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("heads",nargs=4)
    a=p.parse_args()
    extract(a.out,a.heads)
