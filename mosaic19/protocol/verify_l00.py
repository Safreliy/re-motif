"""Join official pilot manifests, CPU witnesses and B logs with explicit SHA checks."""
from collections import Counter
from itertools import product
import json
import math
from pathlib import Path
import sys
from .spider import sha, SHA


def check(value, label):
    if not value:
        raise ValueError(label)


def verify_bricks(bricks,split_sha):
    width = bricks['config']['width']
    check(bricks['inputs_sha256']==split_sha,'bricks inputs')
    controls = {}
    sums = {}
    for name,v in bricks['variants'].items():
        count = sum(map(len,v['maps']))
        size = (len(v['sources'])*2+count)*width*2048*2+count*2+257*4+20
        check(size==v['bytes'] and len(v['maps'])==256,'bricks maps')
        by_doc = v['metrics']['dev']['ridge']['docs']
        sums[name] = by_doc
        nmse = sum(r[2] for r in by_doc.values())/sum(r[3] for r in by_doc.values())
        controls[name] = dict(size=size,nmse=nmse)
    def ratio(name,draw):
        d = sums[name]
        return sum(d[i][2] for i in draw)/sum(d[i][3] for i in draw)
    check(len(sums['shared'])==4,'expected pilot')
    dist = sorted(ratio('shared',draw)-ratio('private_matched',draw)
                  for draw in product(sums['shared'],repeat=4))
    controls['exact_bootstrap'] = [dist[6],dist[249]]
    return controls


def verify(root):
    def read(name):
        return json.loads((root/(name+'.json')).read_bytes())

    a = read('audit_L00')
    early, pilot, full = [read('teacher_'+key) for key in ('early','pilot','full')]
    bank = read('bank_L00_K064_S2_R0')
    replay = read('audit_bank_L00_K064_S2_R0')
    c = read('C_bank_L00_K064_S2_R0')
    check(c['map_sha']==bank['sha256']==replay['sha256'],'bank identity')
    check(c['dev_sha']==bank['inputs']['dev']['sha256'],'C data')
    split_sha = {}
    sequences, docs, samples = [],[],[]
    for r,e,p in zip(a['splits'],early,pilot,strict=True):
        part = r['split']
        check(e['sha256']==p['sha256']==r['sha256']==bank['inputs'][part]['sha256'],part)
        check(r['tokens']==p['tokens']==sum(p['counts'])//8 and p['identity_max_abs']==0,'identity')
        split_sha[part] = r['sha256']
        samples.extend(r['samples'])
        docs.extend(r['docs'])
        sequences.extend(r['sequence_sha'])
    check(len(docs)==len(set(docs))==len(set(sequences))==len(sequences),'duplicate docs')
    check(early==pilot,'metadata changed')
    check(replay['payload_bytes']==sum(bank['payload'].values()),'payload')
    check(math.isclose(replay['gate_l2_vs_source'],bank['delta_gate_l2'],rel_tol=1e-5),'gate drift')
    table = []
    for path in sorted(root.glob('bank_L00_K*_S2_R0_full*q4x*.json')):
        b = json.loads(path.read_bytes())
        args = b['args']
        if args['data'].replace('\\','/')!='data/full':
            continue
        for capture in full:
            record = b['inputs'][capture['split']]
            check(record['sha256']==capture['sha256'] and record['tokens']==capture['tokens'],path)
        k, high, s = args['k'],args['q4'],args['s']
        n = 3*512*2048
        payload = n*(3*k+high)//8 + n*k//128*2 + 256*s*12 + k*512*4
        check(payload==sum(b['payload'].values())<=b['bytes'],'packed bytes')
        check(b['trainable']==k*512+256*s,'trainable')
        train = b['trained']
        rows = list(train['docs'].values())
        check(len(rows)==17,'dev docs')
        nmse = sum(r[2] for r in rows)/sum(r[3] for r in rows)
        check(math.isclose(nmse,train['moe_nmse'],rel_tol=2e-5),'MoE NMSE')
        table.append(dict(name=path.stem,sha256=b['sha256'],payload=payload,
                         ratio=256*(n+n//4096)/payload,nmse=nmse))
    check(table,'missing full logs')
    router = {}
    for key,teacher in [('pilot2',pilot),('full2',full)]:
        routes = read('router_L00_'+key)
        for capture in teacher:
            r = routes[capture['split']]
            check(r['sha256']==capture['sha256'],key)
            check(r['cuda_by_doc']['missing']==0 and r['cuda_by_doc']['probability_rel']==0,'router')
        router[key] = {mode:{field:sum(r[mode][field] for r in routes.values())
                              for field in ('tokens','slots','missing','strict_inversions')}
                       for mode in ('cpu','cuda','cuda_by_doc')}
    b3 = read('audit_bank_L00_K192_S2_R0_full_q4x80')
    matched = next(row for row in table if row['sha256']==b3['sha256'])
    check(matched['payload']==b3['payload_bytes'] and abs(matched['nmse']-b3['moe_nmse'])<1e-5,'B3')
    check(math.isclose(b3['gain_l2_vs_ones'],b3['gain_l2_vs_init_logged'],rel_tol=1e-5),'gain')
    controls = {str(w):verify_bricks(read(name),split_sha)
                for w,name in [(16,'bricks_L00'),(4,'bricks_L00_w4')]}
    sql,spider = read('sql_dev'),read('spider')
    check(spider['sha256']==SHA and sql['source']==spider['files']['dev']['sha256'],'Spider')
    check(sql['tokenizer']==a['tokenizer'],'SQL tokenizer')
    tasks = sql['tasks']
    for k in ('id','prompt_sha256','token_sha256'):
        check(len({r[k] for r in tasks})==len(tasks),k)
    db = {r['db_sha256'] for r in tasks}
    for part,f in spider['files'].items():
        check(len(db & {sha(d) for d in f['dbs']})==(len(db) if part=='dev' else 0),'DB leakage')
    return dict(pilot_sha=split_sha,docs=len(docs),sample_experts=sum(len(r['ids']) for r in samples),
                max_expert_rel=max(max(r['expert_rel']) for r in samples),max_moe_rel=max(r['moe_rel'] for r in samples),
                b1=replay,b3=b3,router=router,bricks=controls,full=table,sql=dict(n=len(tasks),dbs=len(db),tokens=sum(r['length'] for r in tasks),
                                           gold=Counter(r['gold'] for r in tasks)))


if __name__=='__main__':
    print(json.dumps(verify(Path(sys.argv[1])),indent=2,allow_nan=False))
