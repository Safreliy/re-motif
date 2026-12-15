"""Repeat the preselected query evaluations in a new directory with isolated imports."""
import argparse
import json
from pathlib import Path
import shutil

from .archive import digest
from .confirm import commands
from .enqueue import submit


def stage(root, lock, split):
    root.mkdir(exist_ok=False)
    verified = {}
    def copy(name, checksum):
        src = Path(name)
        if src.is_absolute() or '..' in src.parts:
            raise ValueError(name)
        dst = root/src
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        if digest(dst) != checksum:
            raise ValueError('replica mismatch '+name)
        verified[name] = checksum

    for name,checksum in lock['files'].items():
        if name.startswith('cache/') and not name.endswith(('docs.json','docs.npy')):
            continue
        copy(name,checksum)
    if split == 'dev':
        # B shuffle compares against its previously measured development controls.
        source = 'ab/b/domain/results.json'
        copy(source,digest(Path(source)))
    else:
        for d in ('pg','fiqa'):
            source = 'data/'+d+'/test.labeled.jsonl'
            copy(source,digest(Path(source)))
    for name,checksum in lock['base_files'].items():
        if digest(Path('../bge-m3')/name)!=checksum:
            raise ValueError('changed original BGE-M3 checkpoint')
    (root/'inputs.json').write_text(json.dumps(verified,sort_keys=True,indent=2),encoding='utf8')
    print(len(verified),'verified replica inputs')


def jobs(root, lock, split):
    # -I drops the worker's PYTHONPATH. The copy and public dependencies are explicit.
    boot=("import sys,os,runpy;os.chdir(sys.argv.pop(1));"
          "sys.path[:0]=[os.getcwd(),sys.argv.pop(1)];"
          "runpy.run_module(sys.argv.pop(1),run_name='__main__')")
    tasks = list(commands(lock).items())[:7]
    for name,argv in tasks:
        module = argv[1]
        options = list(argv[2:])
        if split=='dev':
            options[options.index('--split')+1]='dev'
            if '--labeled' in options:
                options.remove('--labeled')
        if module in ('mosaic8.train.swap','mosaic8.search.post','mosaic8.bank.switch','mosaic8.inference.replay'):
            options.extend(['--model',str(Path('../bge-m3').resolve())])
        yield name,['-I','-c',boot,str(root.resolve()),str(Path('../deps').resolve()),module,*options]


def compare(root, split):
    paths = [('ce/official','ce/finalpreview',220),('d_test','d_dev',90),
             ('ab/b/switch/'+split,'ab/b/switch/'+split,18),('posttest','post',9)]
    report = {}
    for replica,dev,count in paths:
        source = Path(dev if split=='dev' else replica)
        ranks = sorted((root/replica).glob('*.jsonl'))
        if len(ranks)!=count:
            raise ValueError(f'{replica}: found {len(ranks)}, expected {count}')
        for rank in ranks:
            original = source/rank.name
            if digest(original)!=digest(rank):
                raise ValueError('different ranking '+str(rank))
            report[rank.relative_to(root).as_posix()]=digest(rank)
            if replica=='ce/official':
                vectors=rank.with_suffix('.npy')
                if digest(original.with_suffix('.npy'))!=digest(vectors):
                    raise ValueError('different embeddings '+str(vectors))
                report[vectors.relative_to(root).as_posix()]=digest(vectors)
    print('Verified',len(report),'matching files')
    (root/'verified.json').write_text(json.dumps(report,sort_keys=True,indent=2),encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('stage','verify'))
    p.add_argument('--lock',type=Path,required=True)
    p.add_argument('--sha',required=True)
    p.add_argument('--split',choices=('dev','test'),required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--prefix',required=True)
    args=p.parse_args()
    if digest(args.lock)!=args.sha or (args.split=='test' and args.lock.name!='frozen.json'):
        raise ValueError('expected approved lock')
    if args.action=='stage':
        manifest=json.loads(args.lock.read_text(encoding='utf8'))
        stage(args.out,manifest,args.split)
        for task,argv in jobs(args.out,manifest,args.split):
            print(submit(args.prefix+task,argv))
    else:
        compare(args.out,args.split)
