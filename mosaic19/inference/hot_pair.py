"""Only permit compact vs compact+hot on identical ordered K176 settings."""
import json
from pathlib import Path
import sys
from .network_audit import latest,resolve,validate


def collect(roots,tag,hot):
    path=resolve(roots,f'infer_{tag}.jsonl')
    events=latest(path)
    args=events[0]['args'].copy()
    assert args.pop('tag')==tag and args.pop('hot')==hot
    assert args['compact_ple'] and args['ple']==1 and args['ordered_bank']
    assert args['dense']==4 and args['bank']=='K176_S2_R0_all_q4x131' and args['cap']==0
    assert args['prose'] and args['docs']==17 and args['sql']
    assert len({e['pid'] for e in events})==1
    def select(name,*keys):
        return [tuple(r[k] for k in keys) for r in events if r['event']==name]
    banks=select('bank','layer','sha256')
    inputs=select('dev','corpus','id','targets','token_sha256')
    assert len(banks)==40 and len(inputs)==21
    sql, = [r for r in events if r['event']=='sql']
    questions=[(r['id'],r['token_sha256'],r['db_sha256'],r['gold']) for r in sql['rows']]
    assert len(questions)==24
    summaries=list(validate(path,roots))
    assert len(summaries)==len(args['contexts']) and all(s['complete'] for s in summaries)
    prompt=select('prompt','id','sha256','tokens')
    assert len(prompt)==1
    totals={r['corpus']:r['ppl'] for r in events if r['event']=='total'}
    return (args,banks,inputs,questions,prompt,events[0]['torch_version']),dict(
        tag=tag,pid=sql['pid'],gpu=summaries[0]['gpu'],ppl=totals,sql_correct=sql['correct'],
        sql_nll=sum(r['nll'] for r in sql['rows'])/len(questions))


def compare(roots,plain,hot):
    a,x=collect(roots,plain,False)
    b,y=collect(roots,hot,True)
    # A shorter hot run is allowed only on a prefix of the measured contexts.
    # Require the same prompt source and compare timings only for common lengths.
    base_contexts = a[0].pop('contexts')
    common = b[0].pop('contexts')
    assert common and common == base_contexts[:len(common)]
    assert a==b and y['gpu']-x['gpu']==29458442
    return dict(base=x,hot=y,common_contexts=common,growth_pct={k:100*(y['ppl'][k]/v-1) for k,v in x['ppl'].items()})


if __name__=='__main__':
    print(json.dumps(compare(list(map(Path,sys.argv[3:])),*sys.argv[1:3]),indent=2))
