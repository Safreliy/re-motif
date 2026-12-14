"""Run frozen check_probe.py where the predictions live, exporting only aggregates."""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path

EXPECTED = '0d2b4ea3bf6fad0dd13244de3361bf801d0cb71e3e7ae1b92e2e29d37a81519a'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_verifier():
    current = Path(__file__).resolve()
    path = current.with_name('check_probe.py')
    if not path.exists():
        path = current.parents[3]/'experiments'/'mosaic6'/'model'/'check_probe.py'
    if sha(path)!=EXPECTED:
        raise ValueError('checker differs from freeze')
    spec = importlib.util.spec_from_file_location('check_probe',path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def resolve(directory,pattern,seed):
    path = directory / pattern.format(seed=seed)
    if path.is_file():
        return path
    alternative = path.with_suffix('') if path.suffix=='.gz' else Path(str(path)+'.gz')
    if not alternative.is_file():
        raise FileNotFoundError(path)
    return alternative


def audit(args):
    checker = load_verifier()
    files,rows,scores,classes = [],[],{},{}
    for seed in range(20):
        paths = [resolve(args.root,pattern,seed) for pattern in
                 (args.diagnostic,args.scores,args.classes)]
        for path in paths:
            files.append(dict(path=path.relative_to(args.root).as_posix(),
                              bytes=path.stat().st_size,sha256=sha(path)))
        part = json.loads(checker.read(paths[0]))
        checker.require(len(part)==42 and all(r['seed']==seed for r in part),'bad shard')
        rows.extend(part)
        for r in checker.load_lines([paths[1]]):
            checker.require(r['name'] not in scores,'duplicate score')
            scores[r['name']]=r
        for name,pred in checker.load_lines([paths[2]]):
            checker.require(name not in classes,'duplicate class row')
            classes[name]=pred
    result = checker.verify(rows,scores,classes)
    checker.require(len(result)==2 and {g['inner'] for g in result}=={'silu','identity'},
                    'incomplete architecture pair')
    for group in result:
        checker.require(group['seeds']==list(range(20)) and group['orders']==[0,1,2],
                        'incomplete seed/order coverage')
        subset = [r for r in rows if r['inner']==group['inner']]
        group['lineage_lengths']=dict(Counter(len(link['lineage']) for r in subset for link in r['links']))
        group['by_order']=[checker.summary([r for r in subset if r['order']==o]) for o in group['orders']]
    # All verification functions raise immediately on mismatch. A report is only
    # written on success. Record the exact cardinalities of those comparisons.
    counts = dict(probe_rows=len(rows),probe_predictions=500*len(rows),
                  recomputed_accuracies=3*len(rows),recomputed_changes=2*len(rows),
                  links=sum(len(r['links']) for r in rows),
                  parent_checks=sum(r['pos']-1 for r in rows))
    return dict(files=files,verifier=EXPECTED,wrapper=sha(Path(__file__)),checked=counts,
                mismatches=0,summary=result)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('.'))
    parser.add_argument('--diagnostic',default='t20s{seed:02}.json')
    parser.add_argument('--scores',default='m20s{seed:02}scores.jsonl.gz')
    parser.add_argument('--classes',default='m20s{seed:02}classes.jsonl.gz')
    parser.add_argument('--output',type=Path,default=Path('audit_probes.json'))
    args = parser.parse_args()
    report = audit(args)
    tmp = args.output.with_suffix('.partial')
    tmp.write_bytes((json.dumps(report,sort_keys=True,indent=2)+'\n').encode())
    tmp.replace(args.output)
    print(report['checked'],'mismatches',report['mismatches'],sha(args.output))
