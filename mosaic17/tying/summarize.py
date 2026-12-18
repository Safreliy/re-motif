"""Read train stdout files. Each file must contain just one run."""
import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path


def rows(path):
    seen = set()
    for line in path.read_text(encoding="utf-8-sig",errors="replace").splitlines():
        if '"event": "tying"' not in line:
            continue
        record = json.loads(line[line.index('{"event"'):])
        step = record["step"]
        if step in seen or len(record["pairs"]) != 12:
            raise ValueError(f"bad or repeated step {step} in {path}")
        seen.add(step)
        groups = {}
        for pair, value in zip(record["pairs"], record["values"],strict=True):
            a,b,role,tied = pair
            nx,ny,c,w = value
            if not (nx > 0 and ny > 0 and all(map(math.isfinite,value))):
                raise ValueError(f"undefined cosine {path} {step} {pair}")
            groups.setdefault((role,tied),[]).append((c,w,2*nx*ny*c/(nx*nx+ny*ny)))
        for (role,tied), data in groups.items():
            cos, weights, interference = zip(*data)
            yield dict(source=path.parent.name+"/"+path.name if path.parent.name else path.name,variant=record["variant"],step=step,
                       role=role,tied=int(tied),pairs=len(data),
                       grad_cos=statistics.mean(cos), negative=sum(c<0 for c in cos),
                       weight_cos=statistics.mean(weights),
                       interference=statistics.mean(interference))
    if not seen:
        raise ValueError(f"no probes in {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs",type=Path,nargs="+")
    writer = None
    for path in parser.parse_args().logs:
        for row in rows(path):
            if writer is None:
                writer = csv.DictWriter(sys.stdout,fieldnames=list(row),lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
