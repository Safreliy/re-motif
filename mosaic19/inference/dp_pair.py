"""Matched DP6 runs. Require identical plan and input metadata, expose token changes."""
import csv
import sys
from pathlib import Path
from .network_audit import latest,resolve,validate
from .residency import summarize


def signatures(events):
    def fields(event,*keys):
        return [tuple(row[k] for k in keys) for row in events if row['event']==event]
    args = dict(events[0]['args'])
    args.pop('tag')
    args.pop('compact_ple',None)
    assert args['dp'] and args['dense']==4 and args['ple']==1 and args['chunk']==256
    assert args['contexts']==[64,2048,8192] and args['repeats']==3 and args['decode']==8
    plan, = fields('dp_plan','sha256')
    assert plan[0]=='86d2c0ad378f2a28bc9dfb4760211d1448bc50d5b6f401008ca6c5bb57f546a2'
    prompt, = fields('prompt','sha256','id','tokens')
    inputs = fields('dev','corpus','id','token_sha256','targets')
    assert len(inputs)==21
    return args,events[0]['torch_version'],plan,prompt,inputs


def rows(roots,variant):
    pressure = {(r['tag'],r['context']):r for r in summarize(roots)}
    experiments = []
    for tag in ['dp6ple1',variant]:
        path = resolve(roots,'infer_'+tag+'.jsonl')
        events = latest(path)
        assert bool(events[0]['args'].get('compact_ple'))==(tag==variant)
        summary = list(validate(path,roots))
        assert len(summary)==3 and all(r['complete'] for r in summary)
        trials = {(r['context'],r['rep']):r for r in events if r['event']=='bench'}
        experiments.append((signatures(events),summary,trials))
    (base,a,x),(alt,b,y) = experiments
    assert base==alt
    for orig,compact in zip(a,b):
        ctx = orig['context']
        assert ctx==compact['context'] and orig['gpu']-compact['gpu']==237505320
        assert orig['experts']==compact['experts'] and orig['cache_cuda']==compact['cache_cuda']
        pairs = [(x[ctx,i]['generated'],y[ctx,i]['generated']) for i in range(3)]
        for r in (orig,compact):
            result = pressure[r['tag'],ctx].copy()
            result.update({k:r[k] for k in ('prefill_s','ttft_s','decode_ms','sequences','pilot_ppl','prose_ppl')})
            result['same_sequences'] = sum(u==v for u,v in pairs)
            result['same_first'] = sum(u[0]==v[0] for u,v in pairs)
            result['same_decode_inputs'] = sum(u[:-1]==v[:-1] for u,v in pairs)
            yield result


if __name__=='__main__':
    results=list(rows(list(map(Path,sys.argv[2:])),sys.argv[1]))
    writer=csv.DictWriter(sys.stdout,results[0],lineterminator='\n')
    writer.writeheader()
    writer.writerows(results)
