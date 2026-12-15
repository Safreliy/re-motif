"""Replay all registered test rank comparisons on CPU from committed artifacts."""
from argparse import ArgumentParser, Namespace
import json
import math
from pathlib import Path
import shutil
import tarfile
from tempfile import TemporaryDirectory

from . import auxiliary, clean, rebuild, ce_scores, d_scores, gate, judgment, labels, probes, switch
from .bank import read
from .sensitivity import clusters
from .paired import digest, rows, unique
from .registration import REFERENCES

PUBLISHED = 'db2c4f387c634189172101915a12c1d98a58b699a55a785b6dee6c8d43ac152f'


def equal(a, b, key):
    """Compare full JSON trees, allowing only roundoff changes in floats."""
    if isinstance(a, dict) and isinstance(b, dict) and a.keys()==b.keys():
        for name in a:
            equal(a[name], b[name], f'{key}.{name}')
    elif isinstance(a, list) and isinstance(b, list) and len(a)==len(b):
        for j,(x,y) in enumerate(zip(a,b)):
            equal(x,y,f'{key}[{j}]')
    elif isinstance(a,float) and isinstance(b,(int,float)) and math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-10):
        return
    elif a!=b:
        raise ValueError('difference from recorded evidence at '+key)


def extract(path, target):
    with tarfile.open(path, 'r:gz') as archive:
        archive.extractall(target,filter='data')


def compare(name, result):
    # JSON serializes the object keys to strings and tuples to lists.
    equal(read(REFERENCES.parent / (name+'.json')), json.loads(json.dumps(result)), name)
    print(name, 'OK',flush=True)


def replay(source, data, archive, temp):
    result = source / 'results'
    plans = source / 'train/plans'
    inventory = source / 'train/results/q2_inventory.json'
    dplan = source / 'inference/d_selection.json'
    frozen = result / 'frozen.json'
    compare('gate',gate.gate(frozen,PUBLISHED,plans,inventory,dplan))
    lock = read(frozen)
    compare('labels',labels.audit(data,lock,archive,source/'data/pg-audit.json'))
    released = read(result/'unlock.json')
    if released['lock_sha256']!=PUBLISHED:
        raise ValueError('unexpected release')
    questions = {}
    for domain in ('pg','fiqa'):
        path = data / domain / 'test.labeled.jsonl'
        if digest(path) != released['sha256'][f'data/{domain}/test.labeled.jsonl']:
            raise ValueError('different judgments')
        questions[domain] = unique(rows(path))

    for archive_name in ('test_ce','test_d','test_post','test_b3','switch','test_rebuilt'):
        extract(result / f'{archive_name}.tar.gz',temp)
    base = temp/'ab/b/switch'
    b3 = switch.audit_b3(base,'test',questions)
    b3['shuffle'] = probes.shuffled(base/'test', questions,lock['files'])
    compare('b3_test',b3)
    ddir = temp/'d_test'
    accelerated = d_scores.replay_d(dplan,data,ddir,ddir/'summary.json',split='test',lock=lock)
    compare('d_test',accelerated)
    compare('sensitivity',clusters(data,ddir))
    swap = temp/'ce/official'
    ce = ce_scores.run(Namespace(lock=frozen,published_sha=PUBLISHED,split='test',plans=plans,
                                 inventory=inventory,swap=swap/'swap.json',data=data))
    compare('ce_test',ce)
    rebuilt = rebuild.paired(temp,data,split='test',lock=lock,swap=swap/'swap.json')
    compare('reindex_test',rebuilt)
    extract(result/'test_telemetry.tar.gz',temp/'telemetry')
    compare('clean',clean.verify(temp,result/'test_integration',rebuilt,lock,temp/'telemetry'))
    if digest(source/'data/dba_test.jsonl')!=lock['files']['mosaic8/data/dba_test.jsonl']:
        raise ValueError('changed question attribution')
    compare('cases',judgment.extract_cases(ce,data,sources=source/'data/dba_test.jsonl'))
    aux = temp/'aux'
    refs = source/'search/results/test'
    extract(refs/'ranks.tar.gz',aux)
    shutil.copyfile(refs/'summary.json',aux/'summary.json')
    compare('aux_test', auxiliary.inspect_aux(aux,temp/'posttest',data,swap,lock,'test'))


if __name__ == '__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('fiqa_archive',type=Path)
    parser.add_argument('--source', type=Path,default=Path('mosaic8'))
    args=parser.parse_args()
    with TemporaryDirectory() as folder:
        replay(args.source,args.data,args.fiqa_archive,Path(folder))
