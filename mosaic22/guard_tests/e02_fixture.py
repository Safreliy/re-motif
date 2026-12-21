"""Cross-check E-02 builder and parser with open preparation and synthetic 64-ID windows.

PYTHONPATH=.:mosaic22/audit python -B mosaic22/guard_tests/e02_fixture.py mosaic22/results
Does not open any evaluation directory or start a model.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import math
import sys
from mosaic22.external import e02_main as m
from replay_a import token_sha
from replay_e02 import ARMS, fingerprint
from e02 import DOMAINS, LAYERS, interval
from check_s import require


def dump(path, obj):
    data = json.dumps(obj, sort_keys=True).encode()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def fixture(root):
    records = []
    for i in range(18):
        name = f'F{i+1:02d}'
        ids = [4000+(17*i+j)*19 for j in range(64)]
        record = dict(id=name,domain=DOMAINS[i%3],source='synthetic-'+name,character_offset=0,
                      source_sha256=hashlib.sha256(name.encode()).hexdigest(),token_sha256=token_sha(ids))
        records.append(dict(record,file_sha256=dump(root/(name+'.json'),dict(record,ids=ids))))
    return records


def mock_layer(work, pilots, layer, families, sizing):
    prior = pilots/f'E-02-L{layer}-open-pilot'/'pilot'
    sample = json.loads((prior/'case-00000.json').read_bytes())['row']
    evidence = sizing['pilot_evidence_by_layer'][str(layer)]
    minimum = m.floor_from_pilot(prior/'terminal.json',evidence,layer)
    require(minimum=={0:14799601664,20:14801698816,39:14799601664}[layer],'VRAM floor')
    require(fingerprint(sample['preparation'])==evidence['preparation_sha256'],'preparation')
    plan = m.build_plan(layer,families,sizing,'0'*64,'synthetic',minimum,'1'*64)
    folder = work/str(layer)
    folder.mkdir()
    manifest = folder/'plan.json'
    plan_sha = dump(manifest,plan)
    terminal = {k:plan[k] for k in ('stage','package_id','profile_sha256','mode','require_match',
                                   'required_tokens','protocol_sha256','timeout_s')}
    terminal.update(plan_sha256=plan_sha,status='complete',timeouts=[],missing=[],receipts=[])
    for i,job in enumerate(plan['tasks']):
        item = families[job['family']]
        ids = m.eval_ids(work,item)
        require(not job['open'] and job['ordinal']==i and job['context']==64 and
                job['input_sha256']==token_sha(ids) and 'input_ids' not in job,'case')
        order = [ARMS[(i+j)%7] for j in range(7)]
        if i%2:
            order.reverse()
        scores = {a:dict(tokens=63,elapsed_s=.1,nll_sum=20+(j+1)*(i%5+layer+i*.1))
                  for j,a in enumerate(ARMS)}
        row = dict(sample,output_token_sha256=token_sha(ids[1:]),arm_order=order,ordinal=i+1,
                   case_id=job['case_id'],scores=scores,input_sha256=token_sha(ids),token_sha256=token_sha(ids))
        terminal['receipts'].append(dump(folder/f'case-{i:05d}.json',dict(plan_sha256=plan_sha,row=row)))
    end = folder/'terminal.json'
    dump(end,terminal)
    def parse():
        return m.verified_rows(end,manifest,layer,families,evidence,work)
    complete, summary = parse()
    require(len(complete)==18 and not summary['missing_case_ids'],'panel')
    path = folder/'case-00017.json'
    original = path.read_bytes()
    for field in ('output_token_sha256','ordinal','arm_order','layer','activation_sha256','preparation'):
        obj = json.loads(original)
        if field=='preparation':
            obj['row']['preparation']['shared']['repair_tensors']['up']['sha256'] = '0'*64
        else:
            obj['row'][field] = {'ordinal':7,'layer':23,'arm_order':ARMS[::-1],
                                 'activation_sha256':[]}.get(field,'0'*64)
        terminal['receipts'][-1] = dump(path,obj)
        dump(end,terminal)
        try:
            parse()
        except ValueError:
            continue
        raise AssertionError('mutant accepted: '+field)
    obj = json.loads(original)
    obj['row']['stop']='timeout'
    terminal['receipts'][-1] = dump(path,obj)
    terminal.update(status='incomplete',timeouts=[obj['row']['case_id']])
    dump(end,terminal)
    incomplete, summary = parse()
    require(len(incomplete)==17 and summary['missing_case_ids']==['F18'],'timeout')
    return complete, incomplete


def main(pilots):
    sizing = m.estimate(Path(m.__file__).with_name('e02-sizing-open.json'))
    with TemporaryDirectory() as directory:
        work = Path(directory)
        records = fixture(work)
        families = m.family_index(records)
        data = {}
        for layer in LAYERS:
            data[layer], incomplete = mock_layer(work,pilots,layer,families,sizing)
        out = m.recalculate(families,data)
        for scope,layers in [('equal_layer_average',LAYERS)]+[(f'L{l}',[l]) for l in LAYERS]:
            for a,b in m.CONTRASTS:
                values = [[(data[l][name]['scores'][a]['nll_sum']-data[l][name]['scores'][b]['nll_sum'])/63
                           for l in layers] for name in families]
                check = interval(records,values)
                other = out[scope]['contrasts'][a+'_minus_'+b]
                require(math.isclose(other['delta_nat_per_token'],check['mean'],abs_tol=1e-12) and
                        all(math.isclose(x,y,abs_tol=1e-12) for x,y in zip(other['ci95'],check['ci95'],strict=True)),
                        'stratified estimator')
        data[39] = incomplete
        partial = m.recalculate(families,data,{0,20})
        require('equal_layer_average' not in partial and all(v['ci95'] is None
                for v in partial['L39']['contrasts'].values()),'CI on incomplete layer')
        print('synthetic: 54 cases, 18 modified receipts rejected, 3 timeouts, 32 intervals checked')


if __name__=='__main__':
    main(Path(sys.argv[1]))
