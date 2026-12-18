"""Audit middle and late pilot artifacts on shared inputs. No access to test."""
import argparse
import json
import math
from pathlib import Path
from .check_controls import interval
from .verify_l00 import verify_bricks
from .verify_selection import check, require, CANDIDATES


def run(root,layer,teacher,update=None):
    def source(name):
        return update/name if update and (update/name).exists() else root/name
    def read(stem):
        return json.loads(source(stem+'.json').read_bytes())
    label = f'L{layer:02}'
    plan = check(root,layer)
    if update:
        for k,q in CANDIDATES:
            name = f'bank_{label}_K{k}_S2_R0_all_q4x{q}.json'
            require((root/name).read_bytes()==source(name).read_bytes(),'bank manifest changed')
    captures = {r['split']:r for r in read(teacher) if r['layer']==layer}
    audit = read('audit_'+label)
    origin = read('audit_L00')
    require(origin['tokenizer']==audit['tokenizer'],'tokenizer')
    reference = {r['split']:r for r in origin['splits']}
    routes = read(f'router_{label}_pilot2')
    samples, active, sha = [],{},{}
    for r in audit['splits']:
        s = r['split']
        t = captures[s]
        require(r['sha256']==t['sha256']==plan['inputs'][s]['sha256']==routes[s]['sha256'],'source')
        require(r['docs']==reference[s]['docs'] and r['sequence_sha']==reference[s]['sequence_sha'],'documents')
        require(sum(t['counts'])==8*r['tokens'] and t['identity_max_abs']==0,'teacher')
        cuda = routes[s]['cuda_by_doc']
        require(cuda['slots']==8*r['tokens'] and cuda['missing']==0 and cuda['probability_rel']==0,'router')
        samples.extend(r['samples'])
        active[s] = sum(n>0 for n in t['counts'])
        sha[s] = t['sha256']
    require(set(sha)=={'train','dev','calibration'},'splits')
    result = dict(layer=layer,sha=sha,active=active,
                  max_expert_rel=max(max(r['expert_rel']) for r in samples),
                  max_moe_rel=max(r['moe_rel'] for r in samples),sample_count=len(samples))
    banks = {}
    for (k,q),record in zip(CANDIDATES,plan['records'],strict=True):
        tag = f'{label}_K{k:03}_S2_R0_all_q4x{q}'
        if source('packed_bank_'+tag+'.json').exists():
            p = read('packed_bank_'+tag)
            require(p['dev_sha256']==sha['dev'] and p['bank_sha256']==record['sha256'],'packed data')
            require(p['file_bytes']==record['serialized'],'bank size')
            last, = [r for r in p['timings'] if r['tokens']==1024]
            banks[k] = dict(sha=record['sha256'],nmse=record['dev'],packed_nmse=last['nmse'],
                            rel_l2=last['rel_l2'],ratio=record['ratio'])
            payload = p['payload']
        else:
            # C grouped evaluation is not the resident packed implementation.
            c = read('capped_'+tag)
            require(c['dev_sha']==sha['dev'] and c['map_sha']==record['sha256'],'C inputs')
            union, = [r for r in c['rows'] if r['cap']==0]
            require(union['tokens']==1024,'C coverage')
            banks[k] = dict(sha=record['sha256'],nmse=record['dev'],ratio=record['ratio'],
                            grouped_union_nmse=union['moe_nmse'],rel_naive=union['rel_naive'])
            payload = sum(read('bank_'+tag)['payload'].values())
        training = read('bank_'+tag)
        initial = training['initial']
        final = training['trained']
        def change(draw):
            return sum(sum(data['docs'][j][2] for j in draw)/sum(data['docs'][j][3] for j in draw)*sign
                       for sign,data in [(1,final),(-1,initial)])
        docs = sorted(initial['docs'])
        strata = {}
        for key,(n,a,power) in initial['strata'].items():
            n2,c,power2 = final['strata'][key]
            require(n==n2 and math.isclose(power,power2,rel_tol=2e-5),'stratum')
            strata[key] = dict(slots=n,delta_expert_sse=c-a)
        banks[k]['fit'] = dict(delta=change(docs),ci95=interval(docs,change),
                               by_doc=[change([j]) for j in docs],strata=strata)
        if source('audit_bank_'+tag+'.json').exists():
            b = read('audit_bank_'+tag)
            require(b['sha256']==record['sha256'] and b['payload_bytes']==payload,'replay bytes')
            require(abs(b['moe_nmse']-record['dev'])<1e-5,'replay')
            banks[k]['cpu'] = b
    if layer==37:
        ids = {i for sample in samples for i in sample['ids']}
        prefix = 'model.language_model.layers.37.mlp.'
        expected = {prefix+'gate.weight':1048576}
        for i in ids:
            for proj in ('gate','up','down'):
                key = f'{prefix}experts.{i}.{proj}_proj.weight'
                expected[key] = 1048576
                expected[key+'_scale_inv'] = 256
        require({k:v['n'] for k,v in audit['trace'].items()}==expected,'FP8 trace')
        result.update(unique_experts=len(ids),ranges=len(expected),router=routes)
    result['banks'] = banks
    controls = {}
    primary = plan['records'][0]['docs']
    for line in source(f'controls_{label}_allocate_pilot_dev.jsonl').read_bytes().splitlines():
        c = json.loads(line)
        require(c['sha256']==sha['dev'] and c['calibration_sha256']==sha['calibration'],'DP inputs')
        by_doc = {str(idx):c['docs'][doc][2:] for idx,doc in enumerate(plan['inputs']['dev']['docs'])}
        def ratio(d,draw):
            return sum(d[j][0] for j in draw)/sum(d[j][1] for j in draw)
        def delta(draw):
            return ratio(primary,draw)-ratio(by_doc,draw)
        keys = sorted(primary)
        require(math.isclose(ratio(by_doc,keys),c['moe_nmse'],rel_tol=2e-5),'control sums')
        controls[c['method']] = dict(nmse=ratio(by_doc,keys),bytes=c['bytes'],k176_minus_control=delta(keys),
                                      ci95=interval(keys,delta))
    result['controls'] = controls
    result['bricks'] = {str(w):verify_bricks(read(f'bricks_{label}'+suffix),sha)
                        for w,suffix in [(4,'_w4'),(16,'')] if (root/f'bricks_{label}{suffix}.json').exists()}
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('layer',type=int)
    parser.add_argument('teacher',help='Capture summary stem, e.g. teacher_middle')
    parser.add_argument('--update',type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.root,args.layer,args.teacher,args.update),indent=2,allow_nan=False))
