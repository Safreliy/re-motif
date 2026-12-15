"""Emit or queue the exact RTX commands recorded in the approved evaluation plan."""
import argparse
import json
from pathlib import Path
import shlex

from .archive import digest
from .enqueue import submit


def commands(lock):
    sections = lock['sections']
    selected = {v['id']: v for v in lock['variants']}
    items = []
    def add(name, argv, module):
        if isinstance(argv, str):
            interpreter, *argv = shlex.split(argv)
            if interpreter != 'python':
                raise ValueError(name)
        if argv[:2] != ['-m','mosaic8.'+module] or argv[argv.index('--splits' if module=='search.reindex' else '--split')+1] != 'test':
            raise ValueError(name)
        items.append((name,argv))

    ce, = sections['ce_selection']['commands']
    add('ce',ce,'train.swap')
    if '--labeled' not in items[-1][1]:
        raise ValueError('CE must join the locked labels')
    first,second = sections['b3_selection']['commands']
    add('base',first,'bank.switch')
    add('bank',second,'bank.switch')
    shuffle, = sections['b3_shuffle']['commands']
    add('shuffle',shuffle,'bank.shuffle')
    for d in ('pg','fiqa'):
        add('post_'+d,selected['ridge_'+d]['command'],'search.post')
    dplan, = [v for v in sections.values() if v.get('series')=='D']
    add('speed',dplan['commands']['test'],'inference.replay')
    rebuild = sections['rebuild_selection']
    if len(rebuild['jobs'])!=12:
        raise ValueError('missing rebuilds')
    for j,cmd in zip(rebuild['jobs'],rebuild['commands'],strict=True):
        if shlex.split(cmd) != ['python',*j['argv']]:
            raise ValueError('inconsistent rebuild command')
        add(j['id'],j['argv'],'search.reindex')
    if len(set(name for name,_ in items))!=len(items):
        raise ValueError('duplicate job')
    return {f'T{i:02d}_{name}':args for i,(name,args) in enumerate(items)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lock',type=Path)
    parser.add_argument('--sha',required=True)
    parser.add_argument('--enqueue',action='store_true',help='only after release and successful label join')
    args=parser.parse_args()
    if digest(args.lock)!=args.sha:
        raise ValueError('lock hash mismatch')
    lock=json.loads(args.lock.read_text(encoding='utf8'))
    tasks=commands(lock)
    if args.enqueue:
        if args.lock.name!='frozen.json':
            raise ValueError('preview is not a release')
        from mosaic8.data.unlock import validate_lock
        validate_lock(args.lock,args.sha,Path('.'))
        for name,h in lock['base_files'].items():
            if digest(Path('../bge-m3')/name)!=h:
                raise ValueError('changed model file '+name)
        for d in ('pg','fiqa'):
            if not (Path('data')/d/'test.labeled.jsonl').is_file():
                raise FileNotFoundError('locked labels have not been joined')
        for name,argv in tasks.items():
            path=Path('jobs')/(name+'.job')
            if path.exists():
                if json.loads(path.read_text(encoding='utf8'))!=argv:
                    raise ValueError('changed job '+name)
                continue
            submit(name,argv)
    print(json.dumps(tasks,indent=2))


if __name__=='__main__':
    main()
