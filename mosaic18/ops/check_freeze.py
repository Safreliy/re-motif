"""Validate an announced plan against the deployed bytes before dispatch."""
import argparse
import hashlib
import json
from pathlib import Path

from manifest import manifest


def main():
    p = argparse.ArgumentParser()
    p.add_argument("plan", type=Path)
    p.add_argument("digest")
    a = p.parse_args()
    raw = a.plan.read_bytes()
    if hashlib.sha256(raw).hexdigest() != a.digest:
        raise ValueError("changed freeze file")
    data = json.loads(raw)
    on_gpu = manifest()
    if not data["package"] or any(on_gpu.get(f) != h for f,h in data["package"].items()):
        raise ValueError("package mismatch")
    if not {"mosaic18/train.py","mosaic18/eval/final.py"} <= set(data["package"]):
        raise ValueError("incomplete freeze")
    jobs = data['jobs']
    order = ['d180711','b180711','b180712','d180712','d180713','b180713']
    if [j['id'] for j in jobs] != order:
        raise ValueError("pairing")
    for j in jobs:
        args = j['args']
        seed = j['id'][1:]
        if '--save' not in args or j['gib'] < .28 or '--stop-at' in args:
            raise ValueError(j['id'])
        for k,v in {'--seconds':'420','--seed':seed,'--out':'runs/'+j['id'],
                    '--steps':'8192','--eval-every':'0'}.items():
            if args.count(k) != 1 or args[args.index(k)+1] != v:
                raise ValueError((j['id'], k))
    print(json.dumps(jobs))


if __name__ == '__main__':
    main()
