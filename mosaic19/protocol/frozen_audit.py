"""Audit saved summaries only. Run with python -m mosaic19.protocol.frozen_audit MANIFEST MIRROR OUT [--dev]."""
import argparse, csv, hashlib, itertools, json, math
from collections import Counter
from fractions import Fraction
from pathlib import Path
from .bootstrap import paired
from .pair_sql import paired_sql


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def exact_drop(t,s):
    groups = {}
    for a,b in zip(t['rows'],s['rows'],strict=True):
        assert a['id']==b['id']
        groups.setdefault(a['db_sha256'],[]).append(a['correct']-b['correct'])
    blocks = Counter((len(x),sum(x)) for x in groups.values())
    dist = {(0,0):1}
    for _ in groups:
        nxt = Counter()
        for (n,u),w in dist.items():
            for (m,v),c in blocks.items():
                nxt[n+m,u+v] += w*c
        dist = nxt
    total = len(groups)**len(groups)
    assert sum(dist.values())==total
    ci = []
    acc = 0
    for x,w in sorted((Fraction(100*u,n),w) for (n,u),w in dist.items()):
        acc += w
        while len(ci)<2 and acc*40 >= (1,39)[len(ci)]*total:
            ci.append(float(x))
    return ci


def growth(rows):
    return 100*math.expm1(math.fsum(r['nll_s']-r['nll_t'] for r in rows)/sum(r['targets'] for r in rows))


def language(docs,ref,cand):
    rows = []
    for d in docs:
        t,s = (d['metrics'][k] for k in (ref,cand))
        assert 1<=t['targets']==s['targets']<=255
        row = dict(id=d['id'],domain=d['domain'],targets=t['targets'],nll_t=t['nll'],nll_s=s['nll'])
        if 'kl_sum' in s and 'kl_sum' in t:
            row.update(kl_sum_t=t['kl_sum'],kl_sum_s=s['kl_sum'])
        rows.append(row)
    p = paired(rows)
    lo,hi = p['ci95']['growth_pct']
    out = dict(targets=p['targets'],**p['point'],lo=lo,hi=hi,
               point_le3=p['point']['growth_pct']<=3 if ref=='teacher' else '',
               upper_le3=hi<=3 if ref=='teacher' else '')
    if len(rows)==4:
        exact = sorted(growth(draw) for draw in itertools.product(rows,repeat=4))
        out.update(exact_lo=exact[6],exact_hi=exact[-7])
        for i,r in enumerate(rows):
            out['omit_'+str(r['id'])]=growth(rows[:i]+rows[i+1:])
    return out


def write(path,rows):
    with path.open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def check_totals(metrics,summary):
    count=sum(m['targets'] for m in metrics)
    assert count==summary['targets']
    assert math.isclose(math.exp(math.fsum(m['nll'] for m in metrics)/count),summary['ppl'])
    assert math.isclose(sum(m['correct'] for m in metrics)/count,summary['accuracy'])
    if 'kl' in summary:
        assert math.isclose(math.fsum(m['kl_sum'] for m in metrics)/count,summary['kl'])


def audit(manifest,root,out,dev=False):
    if not __debug__:
        raise RuntimeError("Audit requires assertions enabled")
    assert sha(manifest)=='f831023571d96128bad2413b4a3dbde37f777858ca4a48588755a0a22bd05646'
    cfg = read(manifest)
    split = 'dev' if dev else 'test'
    net = read(root/f'network_frozen_{split}.json')
    assert net['split']==split
    assert net['frozen_sha256']==cfg['routed']['config_sha256']
    assert net['tokenizer']==cfg['teacher']['tokenizer_sha256']
    # Use only the teacher output row metadata. The operator checks the input manifest.
    sql = dict(tasks=net['sql']['teacher']['rows'])
    assert 4<=len(sql['tasks'])<=24
    assert Counter(x['gold'] for x in sql['tasks'])==dict.fromkeys(range(4),len(sql['tasks'])//4)
    domains = {'tech':net['rows'],'prose':net['prose']['rows']}
    docs = {r['id']:r for rows in domains.values() for r in rows}
    assert len(docs)==len(set(r['token_sha256'] for r in docs.values()))==(21 if dev else 20)
    variants = set(cfg['routed']['variants'])
    assert set(net['sql'])==variants and all(set(d['metrics'])==variants for d in docs.values())
    for block in (net,net['prose']):
        for k in variants:
            metrics=[r['metrics'][k] for r in block['rows']]
            check_totals(metrics,block['summary'][k])
    pairs = cfg['routed']['pairs_candidate_reference'].copy()
    if not dev:
        # Operator #11404. No reads of the source split or task manifest.
        assert net['sql_sha256']=='b04aa43eaf0f23db425b22c1c0d2cf115a300912d67a31655050559f362744c9'
        assert len(sql['tasks'])==24 and len({r['db_sha256'] for r in sql['tasks']})==21
        previous=read(root/'network_frozen_dev.json')
        assert previous['manifest']==net['manifest']
        for field in ('id','db_sha256','prompt_sha256','token_sha256'):
            assert not {r[field] for r in sql['tasks']} & {r[field] for r in previous['sql']['teacher']['rows']}
        assert not {r['token_sha256'] for r in docs.values()} & {
            r['token_sha256'] for part in (previous,previous['prose']) for r in part['rows']}
        assert net['data']==cfg['language']['tech']['sha256'] and net['prose']['data']==cfg['language']['prose']['sha256']
        assert set(docs)==set(range(400000,400016))|set(range(450000,450004))
        assert Counter(r['domain'] for r in domains['tech'])=={'docs':5,'python':11}
        for name,variant in [('k176','bank40'),('m8','m8')]:
            path = root/f'frozen_test_{name}_compacthot.jsonl'
            events = [json.loads(x) for x in path.read_bytes().splitlines()]
            def one(kind):
                item, = (e for e in events if e['event']==kind)
                return item
            a = one('start')['args']
            assert a['hot'] and a['compact_ple'] and a['ordered_bank'] and a['sliced_attn']
            assert (a['dense'],a['cap'],a['chunk'],a['cpu_layers'],str(a['release']).strip('#'))==(4,0,256,0,'5317')
            assert not a['contexts'] and a['frozen_split']=='test'
            receipt = one('frozen_inputs')['receipt']
            assert receipt['variants']=={variant:net['manifest']['variants'][variant]}
            for k in ('ids_sha256','rows_sha256'):
                assert one('hot_rows')[k]==cfg['gpu']['ple_artifacts_sha256'][k]
            label = 'gpu_'+name
            seen = set()
            for e in events:
                if e['event']!='test':
                    continue
                d = docs[e['id']]
                assert d['id'] not in seen and e['token_sha256']==d['token_sha256']
                seen.add(d['id'])
                d['metrics'][label]=e
            assert seen==set(docs)
            assert one('loaded')['registered_cpu']==one('loaded')['ple_cpu_bytes']==0
            assert a['depth']==40 and a['ple']==1 and a['allocator_guard']
            assert not any(e['event']=='bench' for e in events)
            for corpus,domain in [('pilot','tech'),('prose','prose')]:
                total,=(e for e in events if e['event']=='total' and e['corpus']==corpus)
                check_totals([r['metrics'][label] for r in domains[domain]],total)
            net['sql'][label]=one('sql')
            pairs.append((label,'teacher'))
        pairs.append(('gpu_m8','gpu_k176'))
    lang,questions=[],[]
    for cand,ref in pairs:
        for domain,rows in domains.items():
            lang.append(dict(candidate=cand,reference=ref,domain=domain,**language(rows,ref,cand)))
        t,s=(net['sql'][k] for k in (ref,cand))
        for item in (t,s):
            assert item['correct']==sum(r['correct'] for r in item['rows'])
            assert math.isclose(item['nll'],math.fsum(r['nll'] for r in item['rows'])/len(sql['tasks']))
        p=paired_sql(sql,t,s)
        lo,hi=exact_drop(t,s)
        questions.append(dict(candidate=cand,reference=ref,n=p['questions'],db=p['databases'],
                              ref_correct=t['correct'],correct=s['correct'],nll=s['nll'],
                              drop_pp=p['drop_pp'],lo=lo,hi=hi,lost=p['lost'],gained=p['gained'],
                              point_le2=p['drop_pp']<=2 if ref=='teacher' else '',
                              upper_le2=hi<=2 if ref=='teacher' else ''))
    out.mkdir(exist_ok=True,parents=True)
    write(out/f'{split}_language.csv',lang)
    write(out/f'{split}_sql.csv',questions)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for k in ('manifest','root','out'):
        parser.add_argument(k,type=Path)
    parser.add_argument('--dev',action='store_true')
    audit(**vars(parser.parse_args()))
