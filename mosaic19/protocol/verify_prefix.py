"""Cross-check four-layer validation and quantify interacting substitutions on L03."""
import json
import sys
from pathlib import Path
from .check_controls import interval
from .verify_selection import require, check


def verify(root):
    def load(key):
        return json.loads((root/(key+'.json')).read_bytes())

    digests = {r['doc']:r['token_sha_i32'] for r in
               json.loads(Path(__file__).with_name('ops_sequences.json').read_bytes())}
    exact = load('ops_official_4')
    require(exact['depth']==4 and len(exact['docs'])==2,'depth')
    for doc in exact['docs']:
        require(digests[doc['doc']]==doc['token_sha_i32'],'official sequence')
        require(len(doc['layers'])==4 and all(r['equal'] and r['max_abs']==0 for r in doc['layers']),'divergence')
        require(doc['mixer_equal'] and not doc['kl_sum'] and not doc['nll_delta'],'head score')
    pilot = check(root,3)
    teacher = {r['split']:r for r in load('teacher_first') if r['layer']==3}
    audit = load('audit_L03')
    ref = {r['split']:r for r in load('audit_L00')['splits']}
    samples = []
    for r in audit['splits']:
        split = r['split']
        require(r['sha256']==teacher[split]['sha256']==pilot['inputs'][split]['sha256'],'activation SHA')
        require(r['sequence_sha']==ref[split]['sequence_sha'] and r['docs']==ref[split]['docs'],'sequences')
        samples.extend(r['samples'])
    router = load('router_L03_pilot2')
    for split,v in router.items():
        require(v['sha256']==teacher[split]['sha256'],'router data')
        r = v['cuda_by_doc']
        require(r['slots']==8*teacher[split]['tokens'] and not r['missing'] and
                not r['probability_rel'],'router mismatch')
    b = load('audit_bank_L03_K176_S2_R0_all_q4x131')
    require(b['sha256']==pilot['records'][0]['sha256'],'bank checkpoint')
    require(abs(b['moe_nmse']-pilot['records'][0]['dev'])<1e-5,'bank replay')
    controls = {}
    for line in (root/'controls_L03_allocate_pilot_dev.jsonl').read_bytes().splitlines():
        c = json.loads(line)
        require(c['sha256']==teacher['dev']['sha256'] and
                c['calibration_sha256']==teacher['calibration']['sha256'],'control SHA')
        nmse = sum(v[2] for v in c['docs'].values())/sum(v[3] for v in c['docs'].values())
        require(abs(nmse-c['moe_nmse'])<1e-5,'control NMSE')
        controls[c['method']] = nmse
    prop = load('ops_propagation')
    for doc,h in prop['token_sha_i32'].items():
        require(h==digests[int(doc)],'propagation tokens')
    values = {(r['doc'],r['layer'],r['model']):r for r in prop['rows']}
    require(len(values)==len(prop['rows'])==96,'propagation grid')
    rows = []
    for corpus,ids in [('pilot',range(300000,300004)),('prose',range(350000,350004))]:
        for k in (176,192):
            def get(doc,key):
                return values[doc,3,f'{key}_{k}']
            for i in ids:
                x,y,z = [get(i,key) for key in ('only0','only3','both')]
                require(x['power']==y['power']==z['power'],'teacher denominator')
                require(x['x_error']==z['x_error'] and x['overlap']==z['overlap'],'prefix changed')
                require(y['x_error']==0 and y['overlap']==y['n'],'teacher input')
            def ratio(key,draw):
                return sum(get(i,key)['error'] for i in draw)/sum(get(i,key)['power'] for i in draw)
            def interaction(draw):
                return ratio('both',draw)-ratio('only0',draw)-ratio('only3',draw)
            rows.append(dict(corpus=corpus,k=k,only0=ratio('only0',ids),only3=ratio('only3',ids),
                             both=ratio('both',ids),nonadditivity=interaction(ids),ci95=interval(ids,interaction),
                             overlap=sum(get(i,'both')['overlap'] for i in ids)/sum(get(i,'both')['n'] for i in ids)))
    return dict(replay=b,controls=controls,max_expert_rel=max(max(s['expert_rel']) for s in samples),
                max_moe_rel=max(s['moe_rel'] for s in samples),samples=len(samples),propagation=rows)


if __name__=='__main__':
    print(json.dumps(verify(Path(sys.argv[1])),indent=2))
