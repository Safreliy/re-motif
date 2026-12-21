"""Build per-layer matched pairs from teacher.stream; keep only compact checkpoints."""
import hashlib
import json
from pathlib import Path
import re
import shutil
import time

import torch
from .train import fit,arguments,combine
from .hybrid import prepare


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def config(layer,data,model,source):
    settings = json.loads(Path(source).read_bytes())
    tag = settings['name']
    assert re.fullmatch('[a-zA-Z0-9_]+',tag)
    args = arguments([])
    extra = settings['training']
    assert set(extra)<=vars(args).keys()-{'tag','seed','model','data','layer','save','private','frozen','signal'}
    vars(args).update(extra)
    if 'quotas' in settings:
        args.budget = json.loads(Path(settings['quotas']).read_bytes())[layer]
    assert args.budget>0 and args.cross>0
    args.model,args.data,args.layer,args.save = str(model),str(data),layer,True
    if 'fixed' in settings:
        record = settings['fixed'][str(layer)]
        assert hashlib.sha256(bytes(record['bits'])).hexdigest()==record['bits_sha256']
        args.fixed = record
    for seed in settings['seeds']:
        for kind in settings['variants']:
            if settings.get('skip_trial'):
                assert kind in ('shared','private','skip','skiponly','skipprivate','owner','frozen')
                a = type(args)(**vars(args))
                assert a.blocks and not a.link and not a.rank and not a.offset
                a.private = kind in ('private','skipprivate')
                if kind=='owner':
                    a.owner_only = True
                if kind=='frozen':
                    a.frozen = True
                if settings.get('preserve'):
                    a.preserve = True
                a.specialize = kind.startswith('skip')
                a.skip_only = kind=='skiponly'
                a.seed = seed
                a.tag = f'{tag}_{kind}_{seed}_L{layer:02}'
                yield a
                continue
            assert kind in ('shared','private','frozen','static','top05','swap05','regular05','nobias','owner')
            a = type(args)(**vars(args))
            a.private,a.frozen = kind=='private',kind=='frozen'
            if kind=='owner':
                a.owner_only = True
            if kind=='nobias':
                assert a.offset>0
                a.nobias = True
            if kind.endswith('05'):
                a.topology = kind
            if kind=='static':
                a.rewire = 0
            if settings.get('gain',False):
                assert a.blocks>0
                a.gain = True
            a.seed = seed
            a.tag = f'{tag}_{kind}_{seed}_L{layer:02}'
            yield a


@torch.inference_mode(False)
@torch.enable_grad()
def build(index,data,model,source):
    from mosaic19.model19 import load_experts
    from mosaic20.controls.local import load,calibrate,solve
    from mosaic20.controls.stream import write
    torch.set_num_threads(1)
    start = time.monotonic()
    runs,summary = Path('runs'),Path('summaries')
    for p in (runs,summary):
        p.mkdir(exist_ok=True)
    tr,td,ts = load(data/f'L{index:02}_train.pt')
    dv,dd,ds = load(data/f'L{index:02}_dev.pt')
    assert set(td).isdisjoint(dd)
    init = True
    for a in config(index,data,model,source):
        artifact = runs/f'a_{a.tag}.pt'
        record = summary/f'a_{a.tag}.json'
        if record.exists():
            previous = json.loads(record.read_bytes())
            previous['args'].setdefault('rewire',0)
            previous['args'].setdefault('offset',0.)
            if previous['args']!=vars(a) or previous['train_sha']!=ts or previous['dev_sha']!=ds:
                raise RuntimeError(f'conflicting inputs {a.tag}')
            if artifact.exists() and digest(artifact)==previous['sha256']:
                print('verified',a.tag,flush=True)
                continue
        if init:
            teacher = load_experts(str(model),index)
            # torch.scatter uses int64 IDs. Reserve their expansion before DP.
            runtime_extra = 6*(256*(a.own//a.width+a.cross)+a.blocks)
            planner = type(a)(**vars(a))
            if getattr(a,"preserve",False):
                planner.full_budget = a.budget
            planner.budget -= runtime_extra
            losses = None if hasattr(a,"fixed") else calibrate(teacher,tr)
            settings = json.loads(Path(source).read_bytes())
            stem = settings['name']
            ref = settings.get('reference',{}).get(str(index))
            if 'reference' in settings:
                assert ref and ref['train_sha']==ts and ref['budget']==a.budget
                assert planner.preserve and a.base=='dp6'
            if hasattr(a,'fixed'):
                assert a.fixed['dev_sha']==ds and not a.offset and a.base=='dp6'
            else:
                candidates = dict(solve(losses,a.budget))
                if ref:
                    from mosaic20.controls.paired import identity, size
                    full = candidates['dp6']
                    assert identity(full)==ref['full_sha'] and size(full)==ref['full_bytes']
                write(summary,str(index),ts,a.budget,candidates,stem)
            if a.offset:
                from .offset import full_control
                if shutil.disk_usage(runs).free < 12*2**30+64*2**20:
                    raise OSError('12 GiB reserve reached')
                full_control(a,teacher,tr,dv,losses,runs,summary,ts,ds,stem)
            if hasattr(a,'specialize'):
                from .skipped import energy,report
                target = energy(dv)
            tr,dv,base,meta = prepare(planner,teacher,tr,dv,losses)
            if hasattr(a,'fixed'):
                assert abs(meta['base_nmse'][1]-a.fixed['base_nmse'])<1e-7
            if ref:
                assert sum(full)-sum(meta['bits'])==1
                assert all((q==b==0 or 2<=b<=q) for b,q in zip(meta['bits'],full,strict=True))
                assert meta['base_bytes']+meta['reserve']+runtime_extra==ref['full_bytes']-3856
            meta['prepare_s'] = time.monotonic()-start
            init = False
        if shutil.disk_usage(runs).free < 12*2**30+meta['reserve']+64*2**20:
            raise OSError('12 GiB reserve reached')
        print('fit',a.tag,flush=True)
        if hasattr(a,'specialize'):
            zero = torch.tensor(meta['bits'],device=tr[0].device)==0
            result,saved = fit(a,teacher,tr,dv,base,zero)
            result['routes'] = report(saved,dv,meta['bits'],target,a.batch)
            rows = [result['routes'][key] for key in ('with_skip','without_skip')]
            assert abs(sum(r['sse'] for r in rows)/sum(r['base_sse'] for r in rows)-result['packed'][1])<1e-4
        else:
            result,saved = fit(a,teacher,tr,dv,base)
        combine(result,saved,meta)
        result['resident_bytes'] = result['total_bytes']+runtime_extra
        assert result['resident_bytes']<=a.budget
        result['train_sha'],result['dev_sha'] = ts,ds
        result['config_sha'] = digest(Path(source))
        temp = artifact.with_suffix('.tmp')
        torch.save(saved,temp)
        result.update(file_size=temp.stat().st_size,sha256=digest(temp))
        temp.replace(artifact)
        assert digest(artifact)==result['sha256']
        temp = record.with_suffix('.tmp')
        temp.write_text(json.dumps(result,separators=(',',':'),allow_nan=False),encoding='utf8')
        temp.replace(record)
        print(a.tag,result['combined_packed'],result['total_bytes'],flush=True)
        del result,saved


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description="Use existing train/dev captures for paired runs.")
    parser.add_argument('source',type=Path)
    parser.add_argument('--layers',type=int,nargs='+',required=True)
    parser.add_argument('--data',type=Path,default=Path('data/mixed'))
    parser.add_argument('--model',type=Path,default=Path(r'E:\MosaicXIX\model'))
    args = parser.parse_args()
    for index in args.layers:
        build(index,args.data,args.model,args.source)
