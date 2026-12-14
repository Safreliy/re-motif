"""Post-freeze exact pixel audit for selected targets versus every clean train partition."""
import hashlib
import json
from pathlib import Path
import sys
import tarfile
from collections import defaultdict
from data import read


def labels(path, domain):
    if domain == 'c100':
        files = ('cifar-100-binary/fine_label_names.txt', 'cifar-100-binary/coarse_label_names.txt')
    else:
        files = ('cifar-10-batches-bin/batches.meta.txt',)
    with tarfile.open(path, mode='r:gz') as tar:
        return [tar.extractfile(f).read().decode().splitlines() for f in files]


def audit(root, paths):
    query = json.loads((root/'test.json').read_bytes())
    tasks = json.loads((root/'splits.json').read_bytes())['tasks']
    test = defaultdict(list)
    train = defaultdict(set)
    check = {}
    for domain, path in zip(('c100', 'c10'), paths):
        names = labels(path, domain)
        x = read(path, domain)[0]
        ids = [hashlib.sha256(p).digest() for p in x['train']]
        check[domain] = set()
        for task, spec in tasks.items():
            if spec['dataset'] != domain:
                continue
            role = spec['split']
            if role == 'target':
                for ci, group in enumerate(query[task]):
                    fine = spec['classes'][ci]
                    for i in group:
                        key = hashlib.sha256(x['test'][i]).digest()
                        test[key].append(dict(domain=domain, task=task, row=i,
                            fine=fine, label=names[0][fine], output=ci,
                            coarse=names[1][int(task[1:])] if domain=='c100' else None))
                        check[domain].add(key)
            for field in ('fit','hold','confirm'):
                if field in spec and any(spec[field]):
                    train[f'{domain}_{role}_{field}'].update(ids[i] for g in spec[field] for i in g)
            if role != 'source':
                for k in ([20,100,500] if domain=='c10' else [20,100] if role=='target' else [100]):
                    group = f'{domain}_{role}_K{k}'
                    for r, support in spec['support'].items():
                        pool = {ids[i] for g in support for i in g[:k]}
                        assert len(pool) == k*len(spec['classes'])
                        train[group+'_r'+r].update(pool)
                        train[group+'_union'].update(pool)
    result = dict(duplicates=[dict(sha256=h.hex(),members=m) for h,m in test.items() if len(m)>1],
                  intersections={key:dict(unique_train_rgb=len(items),
                     test_c100=len(items & check['c100']), test_c10=len(items & check['c10']))
                     for key,items in sorted(train.items())})
    assert all(not (items & test.keys()) for items in train.values())
    return result


if __name__ == '__main__':
    print(json.dumps(audit(Path(sys.argv[1]), sys.argv[2:]), indent=2))
