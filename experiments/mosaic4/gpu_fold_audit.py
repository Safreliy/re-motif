"""Check every supplemental model digest at collection and recount predictions from logs."""
import json
from pathlib import Path
from hashlib import sha256
import argparse

ROOT=Path(__file__).resolve().parents[2]/'docs/mosaic4/raw'
EXPECTED=dict(z30=360,z40=650,z41=650,z42=600,z43=600,z70=600,z71=600,z80=900,z81=900,z90=1300)
EXPECTED.update({f"zc{i}":650 for i in range(6)})


def check(name,models=None):
    folder=ROOT/name
    done=json.loads(folder.with_suffix('.done').read_bytes())
    assert done['code']==0 and done['sha256']==sha256(folder.with_suffix('.plan').read_bytes()).hexdigest()
    files=sorted(folder.glob('[0-9]*.json'))
    assert len(files)==EXPECTED[name]
    keys=set()
    digest=sha256()
    answers=hits=0
    for i,f in enumerate(files):
        row=json.loads(f.read_bytes())
        assert f.name==f'{i:05}.json' and row['checkpoint']==f'{name}/{i:05}.pt'
        digest.update(bytes.fromhex(row['sha256']))
        if models is not None:
            assert sha256((models/row['checkpoint']).read_bytes()).hexdigest()==row['sha256']
        if row['method'] in ('fold_source','deep_source'):
            assert len(row['donors'])==8 and not set(row['donors'])&set(row['recipients'])
            assert row['config']['grow']==bool(i%2)
            continue
        key=tuple(row[k] for k in ('mode','method','task','k','seed','support'))
        key+=(row.get('rounds'),)
        assert key not in keys
        keys.add(key)
        if name!='z30':
            assert row['split']=='source_fold' and int(row['task'][1:])//2==row['block']
            assert row['n']==1200
            for k in ('source','weights'):
                if k in row:
                    src=json.loads((ROOT/row[k]).with_suffix('.json').read_bytes())
                    assert src['sha256']==row[k+'_sha'] and src['seed']==row['seed']
                    assert row['task'] in src['recipients'] and src['block']==row['block']
        if 'prefixes' in row:
            runs=list(row['prefixes'].values())
            assert len(runs)==5
            for k,run in row['prefixes'].items():
                scores=row['correct'][:int(k)]
                assert run['winner']==scores.index(max(scores))
                assert run['unique']==len(set(row['map_sha'][:int(k)]))
        elif 'single' in row:
            runs=[row['single'],row['five']]
            assert runs[0]['correct']==runs[1]['inner_folds'][4]
        else:
            runs=[row]
        for run in runs:
            n=row['n']
            assert n%5==0 and len(run['pred'])==n and all(0<=p<5 for p in run['pred'])
            tally=sum(j//(n//5)==p for j,p in enumerate(run['pred']))
            assert tally==(run['hits'] if 'hits' in run else run['correct'])
            answers+=n
            hits+=tally
    return dict(checkpoints=len(files),digest=digest.hexdigest(),keys=len(keys),answers=answers,hits=hits)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--models',type=Path,help='Directory of unpacked models for digest verification')
    parser.add_argument('names',nargs='*',default=list(EXPECTED))
    args=parser.parse_args()
    print(json.dumps({k:check(k,args.models) for k in args.names},indent=2))
