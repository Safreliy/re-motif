"""Construct and check the precommitted list before the only sealed evaluation."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from campaign import BASE, ALL, CANDIDATES, SEEDS, RAW, ROOT
from extend import add, save, load

SEAL='2df8076453700aeee38d3577cbf6a4d440e2a17c89b947a4295bb9a741d51544'
DATA='f7da1626a1468f48f5897932eaa7fd68cb33fd40f5a3222ea3e6ff924dcc57c1'


def require(test,reason):
    if not test:
        raise ValueError(reason)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def expected(selection=None,scaled=None):
    if selection is None:
        selection=json.loads((ROOT/'selection.json').read_text())
    if scaled is None:
        scaled=json.loads((ROOT/'selection_large.json').read_text())
    def key(n):
        r=selection[n]
        with (RAW/r['cells'][0]['run']/'metrics.jsonl').open() as f:
            params=json.loads(next(f))['params']
        return float(min(r['mean_dev_nll'].values())),params,n
    best=min(CANDIDATES,key=key)
    for group,names,seeds in [
            ('',ALL,SEEDS),('wall_',BASE+(best,),SEEDS),
            ('large_',tuple(n for n in BASE if n!='tied')+(best,),SEEDS[:2])]:
        for seed in seeds:
            for n in names:
                chosen=scaled[group+n] if group=='large_' else selection[n]
                config=dict(chosen['config'],seed=seed,lr=chosen['lr'],save=True)
                if group=='wall_':
                    config.update(wall_s=48,warmup=204)
                yield f'{group}{n}_{seed}',config


def check(name,cfg):
    require(cfg==load(name),name+' config')
    require((RAW/(name+'.rc')).read_text()=='0',name+' return code')
    rows=[json.loads(l) for l in (RAW/name/'metrics.jsonl').read_text().splitlines()]
    first,end=rows[0],rows[-1]
    require(first['config']==cfg and first['data_sha256']==DATA,name+' inputs')
    require(first['event']=='start' and end['event']=='end',name+' incomplete')
    require(end['tokens']==8192*end['step'],name+' token count')
    dev=[r for r in rows if r['event']=='dev'][-1]
    require(dev['step']==end['step'] and len(dev['docs'])==60 and dev['n_tokens']==321863,name+' endpoint')
    require(math.isclose(dev['nll_sum'],math.fsum(d['nll_sum'] for d in dev['docs']),rel_tol=1e-12),name+' NLL')
    if cfg.get('wall_s'):
        require(end['prior_step_s']<48<=end['train_s'] and len(dev['trace'])==end['step'],name+' wall')
    else:
        require(end['step']==4096,name+' steps')


def lock():
    require(sha(RAW/'seal'/'manifest2.json')==SEAL,'wrong sealed manifest')
    entries=dict(expected())
    require(len(entries)==138,'incomplete design')
    for name,cfg in entries.items():
        check(name,cfg)
    out=ROOT/'ids.json'
    body=json.dumps(list(entries),indent=2)+'\n'
    require(not out.exists() or out.read_text()==body,'list changed')
    out.write_text(body)
    print('Verified final logs, upload ids.json to XIV root',sha(out))
    add('freeze',['src/freeze.py','--root','raw','--list','ids.json','--sealed','sealed2',
                  '--out','raw/freeze.json'])
    save()


def audit():
    path=RAW/'freeze.json'
    plan=json.loads(path.read_text())
    require(plan['manifest_sha256']==SEAL and plan['data_sha256']==DATA,'dataset mismatch')
    entries=dict(expected())
    require(len(entries)==138 and [r['name'] for r in plan['runs']]==list(entries),'wrong lock')
    require(json.loads((ROOT/'ids.json').read_text())==list(entries),'wrong IDs')
    for row in plan['runs']:
        name=row['name']
        cfg=entries[name]
        fingerprint=hashlib.sha256(json.dumps(cfg,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        require(row['config']==cfg and fingerprint==row['config_sha256'],name)
        require(len(bytes.fromhex(row['checkpoint_sha256']))==32,name)
        verified=RAW/name/'restored.json'
        if verified.exists():
            prev=json.loads(verified.read_text())
            require(prev['checkpoint_sha256']==row['checkpoint_sha256'],name+' checkpoint changed')
    print('locked',len(entries),sha(path))
    return sha(path)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['lock','audit','reveal'])
    parser.add_argument('--sha')
    args=parser.parse_args()
    if args.action=='lock':
        lock()
    else:
        digest=audit()
        if args.action=='reveal':
            require(args.sha==digest,'provide independently checked hash')
            add('reveal',['src/reveal.py','--root','raw','--sealed','sealed2',
                          '--freeze','raw/freeze.json','--sha',digest])
            save()
