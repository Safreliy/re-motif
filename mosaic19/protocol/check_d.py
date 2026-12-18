"""Independent D audit. Only summaries, no test prompts or tensors."""
from collections import Counter
from fractions import Fraction
from itertools import product
import hashlib
import json
import math
from pathlib import Path
import sys
from .verify_selection import require


def exact(t,s):
    # Each database contributes (size, net wins); equal database sampling probability.
    groups = {}
    for i,a in t.items():
        groups.setdefault(a['db_sha256'],[]).append(s[i]['correct']-a['correct'])
    dist = Counter((len(v),sum(v)) for v in groups.values())
    states = {(0,0):1}
    for _ in groups:
        new = Counter()
        for (n,d),w in states.items():
            for (a,b),k in dist.items():
                new[n+a,d+b] += w*k
        states = new
    total = len(groups)**len(groups)
    require(sum(states.values())==total,'bootstrap mass')
    quant = []
    cumulative = 0
    for value,mass in sorted((Fraction(100*d,n),w) for (n,d),w in states.items()):
        cumulative += mass
        while len(quant)<2 and 40*cumulative >= (1,39)[len(quant)]*total:
            quant.append(float(value))
    return dict(delta_pp=100*sum(map(sum,groups.values()))/len(t),ci95=quant,
                delta_nll=math.fsum(s[i]['nll']-t[i]['nll'] for i in t)/len(t))


def run(base,update):
    def read(name):
        return json.loads(((update/name) if (update/name).exists() else base/name).read_bytes())
    d = read('Dsql.json')
    bank = read('banks_all_K176_q4x131_0_40.json')['39']
    require(bank['sha256']==d['bank_sha'] and bank['bytes']==d['bank_bytes'],'L39')
    require(d['script']=='bab7030ee4195feacb0d42c6bb7bb989ddd3546e90b510f027ad42c7e563ca1d','script')
    spider = read('spider.json')['files']
    seen = set()
    out = {}
    for ordinal,split in enumerate(['train','calibration','dev'],1):
        meta = d['splits'][split]
        require(meta['source']==spider[split]['sha256'],'split SHA')
        allowed = {hashlib.sha256(s.encode()).hexdigest() for s in spider[split]['dbs']}
        tasks = {v['id']:v for v in meta['tasks']}
        require(len(tasks)==len(meta['tasks'])==24 and Counter(v['gold'] for v in tasks.values())==Counter({k:6 for k in range(4)}),'tasks')
        require(all(i//100000==ordinal for i in tasks),'ID')
        db = {v['db_sha256'] for v in tasks.values()}
        keys = db | set(tasks)
        for field in ('token_sha256','prompt_sha256'):
            digests = {v[field] for v in tasks.values()}
            require(len(digests)==24,'duplicates')
            keys.update(digests)
        require(db<=allowed and seen.isdisjoint(keys),'DB or task leakage')
        seen.update(keys)
        scores = d['outputs'][split]['scores']
        rows = {}
        for name,v in scores.items():
            r = {x['id']:x for x in v['rows']}
            require(r.keys()==tasks.keys() and len(v['rows'])==24,'outputs')
            for i,x in r.items():
                require(all(x[k]==tasks[i][k] for k in ('gold','db_sha256','prompt_sha256','token_sha256')),'pair')
                require(x['correct']==(x['gold']==x['pred']),'accuracy')
            require(v['correct']==sum(x['correct'] for x in r.values()) and
                    math.isclose(v['nll'],math.fsum(x['nll'] for x in r.values())/24),'scores')
            rows[name] = r
        out[split] = dict(databases=len(db),scores={k:[v['correct'],v['nll']] for k,v in scores.items()})
        if split=='dev':
            require(meta['tasks']==read('sql_dev.json')['tasks'],'original prompts')
            require(scores['native']['rows']==read('network_full176.json')['sql']['teacher']['rows'],'native')
            out['dev_pairs'] = {a+'_vs_'+b:exact(rows[b],rows[a]) for a in ['fixed','static','dynamic','lora']
                                for b in ['native','fixed','dynamic'] if a!=b}
    require(set(d['splits'])=={'train','calibration','dev'},'test')
    out['fit'] = {}
    for mode,f in d['fits'].items():
        require([x['step'] for x in f['history']]==[0,1,2,4,8,16],'checkpoints')
        best = min(f['history'],key=lambda x:x['calibration'])
        require(best['step']==f['selected'] and best['calibration']==f['selected_calibration'] and
                abs(best['calibration']-out['calibration']['scores'][mode][1])<1e-6,'selection')
        p = 512+(0 if mode=='static' else 10*(2048+512))
        require(p==f['trainable'] and 4*p==f['extra_bytes'],'budget')
        out['fit'][mode] = [best['step'],p,d['bank_bytes']+4*p]
    require(d['best']==min(d['fits'],key=lambda k:d['fits'][k]['selected_calibration'])=='lora','best')
    out['refine'] = {}
    for seed in [1901,1902,1903]:
        r = read(f'Drefine_{seed}.json')
        filename = 'D00'+('' if seed==1901 else '_'+str(seed))+'.jsonl'
        meta,_,fixed,_,static,dynamic,lora,*_ = map(json.loads,(base/filename).read_bytes().splitlines())
        require(meta['sha']==r['sha'] and meta['options']['steps']==160 and r['seed']==seed,'D00 hashes')
        require(r['trainable']==64*3*2048*512+512 and r['bytes']==fixed['bytes']==402659328,'storage')
        require(dynamic['trainable']==lora['trainable']==26112 and dynamic['bytes']==lora['bytes']==402761728,'LoRA')
        require(static['train_loss'][0][1]==r['static_initial_loss'],'initial')
        keys = sorted(fixed['dev_doc'])
        require(keys==sorted(r['dev_doc'])==[str(300000+i) for i in range(4)],'docs')
        def rel(rec,draw,j=1):
            return math.sqrt(sum(rec['dev_doc'][i][j] for i in draw)/sum(rec['dev_doc'][i][j+2] for i in draw))
        for j in (0,1):
            require(math.isclose(rel(r,keys,j),r['dev_relative_l2'][j],rel_tol=1e-5),'rel')
        changes = sorted(rel(r,x)-rel(fixed,x) for x in product(keys,repeat=4))
        out['refine'][seed] = dict(relative_l2=r['dev_relative_l2'],fixed=fixed['dev_relative_l2'],
                                delta_moe=rel(r,keys)-rel(fixed,keys),ci95=[changes[6],changes[249]])
    return out


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[2])),indent=2))
