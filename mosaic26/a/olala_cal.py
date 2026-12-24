"""Independent audit of full-model calibration for A overlays, paired by document."""
import json
import math
from pathlib import Path
import random
from statistics import mean,stdev
import sys
from .ledger import sha


def audit(raw,summary,plans):
    selection = summary/'selection-a.json'
    plan = json.loads(selection.read_text())
    inputs = json.loads((raw/'job.json').read_text())['inputs_sha256']
    binding = json.loads((plans/'binding.json').read_text())
    for key,path in [('source_plan',plans/'source.json'),('registered_plan',plans/'registered.json'),
                     ('job',raw/'job.json'),('receipt',raw/'gpu.receipt.json'),('selection',selection)]:
        assert sha(path)==binding[key+'_sha256']
    assert inputs['plan.json']==binding['source_plan_sha256']
    assert plan['cal_plan_sha256']==binding['registered_plan_sha256']
    source = json.loads((plans/'source.json').read_text())
    for name,patches in source['arms'].items():
        for patch in patches:
            patch['artifact']='D:/MosaicXXVI/d-cal-a/'+patch['artifact']
    assert source==json.loads((plans/'registered.json').read_text())
    for patches in source['arms'].values():
        for patch in patches:
            del patch['artifact']
    assert source['arms']==plan['arms']
    local = json.loads(Path(__file__).with_name('l00.json').read_text())
    prior = {f"a-{e['mode']}-{e['seed']}":e['sha'] for e in local['runs']}
    assert inputs['a_overlay.py']==sha(Path(__file__).with_name('overlay.py'))
    assert plan['primary_contrast']=='adaptive-replay'
    reference = json.loads((summary/'cal-a-summary.json').read_text())
    docs,means = {},{}
    for name,models in plan['arms'].items():
        file = raw/(name+'.jsonl')
        assert sha(file)==plan['cal_evidence_sha256'][file.name]
        h,*lines,end = map(json.loads,file.read_text().splitlines())
        assert h['split']=='cal' and h['metric']==plan['metric']
        assert h['plan_sha256']==inputs['plan.json']
        assert h['documents_sha256']==inputs['documents.json']
        assert h['header_sha256']==plan['header_sha256']
        assert end['arm']==h['arm']==name and end['status']=='complete'
        if name!='native':
            spec, = models
            assert spec['expert_ids']==[143,72,83,64] and spec['layer']==0
            assert spec['sha256']==prior[name]==inputs['patches/'+name[2:]+'.pt']
        rows = [r for r in lines if 'doc_id' in r]
        assert all(r['tokens']==127 and r['arm']==name for r in rows)
        docs[name] = {r['doc_id']:r['nll_sum']/127 for r in rows}
        assert len(rows)==len(docs[name])==24 and end['tokens']==3048
        means[name] = mean(docs[name].values())
        assert math.isclose(math.exp(means[name]),end['ppl'],rel_tol=1e-10)
    ids = sorted(docs['native'])
    assert all(sorted(d)==ids for d in docs.values())
    results = {}
    for contrast,recipe in plan['contrast_table'].items():
        pairs = recipe['pairs']
        by_seed = {k:means[a]-means[b] for k,(a,b) in pairs.items()}
        by_doc = [mean(docs[a][i]-docs[b][i] for a,b in pairs.values()) for i in ids]
        reported = reference['contrasts'][contrast]
        assert math.isclose(mean(by_doc),reported['delta_nll'],abs_tol=1e-12)
        for k,v in by_seed.items():
            assert math.isclose(v,reported['paired_seed_delta_nll'][k],abs_tol=1e-12)
        rng = random.Random(2601)
        dist = sorted(sum(rng.choices(by_doc,k=24))/24 for _ in range(20000))
        results[contrast] = dict(by_seed=by_seed,sd=stdev(by_seed.values()),delta_nll=mean(by_doc),
            ppl_percent=100*math.expm1(mean(by_doc)),ci95_docs=[dist[499],dist[19499]],
            improved_docs=sum(x<0 for x in by_doc))
    return dict(selection=sha(selection),gpu_plan=inputs['plan.json'],selection_plan=plan['cal_plan_sha256'],
                nll=means,results=results)


if __name__=='__main__':
    print(json.dumps(audit(*map(Path,sys.argv[1:])),indent=2))
