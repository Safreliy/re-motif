"""Verify readout buffers, training parameter sets and reuse in validation controls."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch
from train import defaults, make
from recount import check, read_jobs
import stats


def verify_net(cfg,library_dir):
    c = defaults(**cfg)
    check(c['phase']=='val' and not c['train_head'] and c['source'],'non-discrete setup')
    net = make(c,library_dir/'logs')
    w,l,n,t = c['W'],c['L'],c['C'],len(c['tasks'])
    method = c['cell']
    learned = method[1]=='l'
    parameters = {'addr_logits'} | ({'route_logits'} if learned else set())
    check(set(dict(net.named_parameters()))==parameters,'unexpected parameter')
    check(net.hier==(method[0]=='h') and net.route==('learned' if learned else 'fixed'),'cell')
    check(not net.head.requires_grad and not net.bias.requires_grad and not net.bank.requires_grad,'grad')
    expected = np.zeros((w,n))
    expected[np.arange(w),np.arange(w)%n] = 1
    expected /= np.sqrt(expected.sum(0))
    check(net.head.shape==(t,w,n) and np.allclose(net.head.numpy(),expected,rtol=1e-7,atol=0),'readout')
    check(not torch.any(net.bias),'bias')
    trainable = t*w*l*((8 if net.hier else 64)+4*int(learned))
    expected_cost = dict(params=trainable,map_bits=w*l*((3 if net.hier else 16)+2*int(learned)),
                         bank_bits=1024+128*int(net.hier))
    cost = net.cost()
    check(all(cost[k]==v for k,v in expected_cost.items()),'model cost')
    return expected_cost


def verify_grid(grid):
    out = {}
    used = set()
    for width in (64,256):
        for length in (8,16):
            for shot in (5,20,100):
                label = f'{width}x{length}/{shot}'
                grouped = {}
                combined = []
                head = grid[width,0,shot,'head','head']
                check(len(head)==36,'heads per width/shot')
                for family in ('own','shared','rms'):
                    combined_rows = []
                    for m in stats.METHODS:
                        variant = family
                        if family=='shared' and m=='hl':
                            variant='own'
                        if family=='rms' and m.startswith('h'):
                            variant='rms_defs'
                        rows = grid[width,length,shot,m,variant]
                        check(len(rows)==36,'cell '+label+' '+m+' '+variant)
                        combined_rows.extend(dict(r,method=m) for r in rows)
                    report = stats.compare(combined_rows)
                    check(report['levels']==dict(task=[12,13,14,15],seed=[100,101,102],rep=[0,1,2]),label)
                    grouped[family] = {m:v['mean'] for m,v in report['accuracy'].items()}
                    combined.extend(dict(r,method=family+'_'+r['method']) for r in combined_rows)
                # One head per width/shot paired with both depths. HL own and shared reuse one job.
                methods = [f+'_'+m for f in ('own','shared','rms') for m in stats.METHODS]+['head']
                _,x = stats.cube(combined+head,methods)
                check(np.array_equal(x[...,3],x[...,7]),'HL double count')
                for r in combined+head:
                    used.add(r['id'])
                contrasts = {}
                for j,f in enumerate(('own','shared','rms')):
                    ff,fl,hf,hl = np.moveaxis(x[...,4*j:4*j+4],-1,0)
                    effects = [hl-ff,hl-fl,hl-hf,hl-hf-fl+ff,((hf-ff)+(hl-fl))*.5,hl-x[...,12]]
                    names = ('hl-ff','hl-fl','hl-hf','interaction','hierarchy','hl-head')
                    contrasts.update({f+'/'+n:v for n,v in zip(names,effects)})
                contrasts['rms-shared/hierarchy'] = contrasts['rms/hierarchy']-contrasts['shared/hierarchy']
                contrasts['rms-shared/hl'] = x[...,11]-x[...,7]
                grouped['family240'] = {k:stats.interval(v,240) for k,v in contrasts.items()}
                check(len(contrasts)==20,'family size')
                grouped['head'] = float(x[...,12].mean())
                out[label] = grouped
    check(len(used)==(1188+54)*4,'distinct reused rows')
    return out


def inspect(rows,source,grid,fingerprints):
    from final_audit import library_digest
    seen = {}
    for r in rows:
        c = r['config']
        check(r['phase']=='val' and c['steps']==200 and c['tasks']==[12,13,14,15],'validation only')
        w,l,k = c['W'],c['L'],c['shot']
        check(w in (64,256) and k in (5,20,100) and c['batch']==128,'data')
        check(not c.get('common_init') and not c.get('map_seeds'),'default start')
        if r['method']=='head':
            check(c['lr']==.001 and r['stats']['params']==(w+1)*5,'head')
            grid[w,0,k,'head','head'].append(r)
            continue
        if c['id'] not in seen:
            seen[c['id']] = verify_net(c,source)
        expected = seen[c['id']]
        check(all(r['stats'][name]==v for name,v in expected.items()),'actual parameters')
        check(r['stats']['map_breakdown']['head']==0,'stored real head')
        m,v,s = c['cell'],c['variant'],c['seed']
        origin = f"v08_cifar_{m if v=='own' else 'hl'}_{s}"
        check(c['source']==origin,'wrong source')
        if v in ('own','shared'):
            lib = json.loads((source/'libraries'/(origin+'.json')).read_bytes())
            check(library_digest(lib,m.startswith('h'))==r['library_hash'],'actual library')
        key = (m[0],m if v=='own' and m!='hl' else ('rms' if v.startswith('rms') else 'hl'),s)
        check(fingerprints.setdefault(key,r['library_hash'])==r['library_hash'],'inconsistent library')
        grid[w,l,k,m,'rms_defs' if v=='rms' and m[0]=='h' else v].append(r)
    return len(seen)


def audit(root):
    from final_audit import DOCS, freeze_files
    from recount import verify_counts, verify_splits, sha
    path = root/'discrete_val'
    raw = (path/'discrete_val.json').read_bytes()
    check(sha(raw)=='e815a13721a0fecc4140f70b0990e6826cea879606c6497f90ac6e3580842ca1','plan')
    expected = {j['id']:j for j in json.loads(raw)}
    inputs = {'discrete_val':list(read_jobs(path)),
              'headless':[r for r in read_jobs(root/'headless')
                          if r['dataset']=='cifar' and r['config']['W'] in (64,256)
                          and r['config']['variant'] in ('own','rms_defs')],
              'check_controls':[r for r in read_jobs(root/'check_controls') if r['method']=='head']}
    frozen = freeze_files()
    files = ['bench.py','controls.py','data.py','graph.py','model.py','train.py']
    code = {k:frozen[k] for k in files}
    templates = {(r['seed'],r['rep']):r for r in expected.values()
                 if r['method']=='head' and r['W']==64 and r['shot']==5}
    paired_samples = {}
    totals,grid,fps = {},defaultdict(list),{}
    for name,rows in inputs.items():
        n = verify_counts(rows)
        verify_splits(rows,json.loads((DOCS/'splits-v2.json').read_bytes()))
        for r in rows:
            c = r['config']
            check(r['code']==code,'different frozen trainer')
            k = (c['W'],r['shot'],r['seed'],r['rep'],r['task'])
            desc = (r['support'],r['query'])
            check(paired_samples.setdefault(k,desc)==desc,'different samples or input moments')
            if name=='check_controls':
                expected_head = defaults(**templates[r['seed'],r['rep']])
                expected_head['shot'] = 20
                ignore = {'id','family','bench','examples','export'}
                check(all(c.get(t)==expected_head.get(t) for t in (set(c)|set(expected_head))-ignore),
                      'reused training configuration')
        if name=='discrete_val':
            check(set(expected)=={r['config']['id'] for r in rows},'missing jobs')
            for r in rows:
                cfg = r['config']
                check(all(cfg[k]==v for k,v in expected[cfg['id']].items()),'changed job')
        for key in {r['config']['source'] for r in rows if r['config'].get('source')}:
            f = Path('libraries')/(key+'.json')
            check((root/name/f).read_bytes()==(root/'val2'/f).read_bytes(),'changed library')
        net_count = inspect(rows,root/'val2',grid,fps)
        totals[name] = dict(jobs=n['jobs'],task_rows=n['rows'],discrete_jobs=net_count,
                            additional_steps=n['adapt_steps'] if name=='discrete_val' else 0)
    check([r['jobs'] for r in totals.values()]==[1161,72,9],'job reuse')
    return dict(summary=totals,cells=verify_grid(grid))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operator',type=Path)
    torch.set_num_threads(1)
    print(json.dumps(audit(parser.parse_args().operator),sort_keys=True,indent=2))
