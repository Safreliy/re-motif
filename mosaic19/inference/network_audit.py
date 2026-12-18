"""Validate final inference runs against independent Qwen4 header totals."""
import csv
import json
import math
from pathlib import Path
from statistics import median
import sys


def latest(log):
    """Read the last attempt without combining PIDs or hiding malformed rows."""
    rows = []
    lines = log.read_bytes().splitlines(keepends=True)
    for i,line in enumerate(lines):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except (json.JSONDecodeError,UnicodeDecodeError):
            if i!=len(lines)-1 or line.endswith(b'\n'):
                raise
            print(log.name,'truncated tail',file=sys.stderr)
            break
        if row['event']=='start':
            rows = []
        elif not rows:
            raise ValueError(f'{log.name}: event before start')
        rows.append(row)
    return rows


def logs(roots):
    """Rightmost mirror wins for an updated tag. No concatenation of duplicates."""
    by_name = {p.name:p for root in roots for p in root.glob('infer_*.jsonl')}
    return [by_name[k] for k in sorted(by_name)]


def resolve(roots,name):
    return next((root/name for root in reversed(roots) if (root/name).exists()),roots[-1]/name)


def validate(log,roots=()):
    rows = latest(log)
    if not rows:
        print(log.name,'empty log',file=sys.stderr)
        return
    a = rows[0]['args']
    if a['depth']!=40:
        return
    def all_of(name):
        return [r for r in rows if r['event']==name]
    if not all_of('loaded'):
        print(log.name,'incomplete load',file=sys.stderr)
        return
    assert len({r['pid'] for r in rows})==1
    assert [r['layer'] for r in all_of('layer')]==list(range(40))
    weights, = all_of('loaded')
    if a['bank']:
        assert [r['layer'] for r in all_of('bank')]==list(range(40))
    ple, = all_of('ple')
    if a.get('compact_ple'):
        assert a['ple']==1
        hot_bytes = 223170*(128+4)+2 if a['hot'] else 0
        assert ple['registered_cuda']==160003584*16+160003584//2+160003584//256*4+hot_bytes
    elif not a['hot'] and a['ple_head'] is None:
        assert ple['registered_cuda']==(160003584*(16*a['ple']+2) if a['ple'] else 0)
    assert weights['ple_cpu_bytes']==(0 if a['ple'] else 20480458754)
    expert = weights['experts_bytes']
    dense = 2796027904*(16*a['dense']+2)//128
    # Fixed parameters, persistent buffers and two RoPE runtime tensors.
    expected = 58649112 + 256 + dense + expert + ple['registered_cuda']
    assert expected==weights['registered_bytes']==weights['registered_cuda']+weights['registered_cpu']
    if not a['cpu_layers']:
        assert weights['registered_cpu']==0
    common = dict(tag=a['tag'],pid=weights['pid'],experts=expert,ratio=32220119040/expert,
                  gpu=weights['registered_cuda'],cpu=weights['registered_cpu']+weights['ple_cpu_bytes'],
                  load_peak=weights['peak_allocated'],load_reserved=weights['peak_reserved'])
    ready = all_of('cuda_ready')
    for name, event in [('ready',ready[0] if ready else {}),('loaded',weights)]:
        common[name+'_utc_ns'] = event.get('utc_ns')
        common[name+'_device_used'] = event.get('physical_used')
        for k in ('shared','dedicated'):
            common[name+'_'+k] = (event.get('wddm') or {}).get(k)
    if a['bank']:
        matched = []
        for entry in all_of('bank'):
            name = f"L{entry['layer']:02}_{a['bank']}"
            assert Path(entry['path'].replace(chr(92),'/')).name==name+'.pt'
            manifest = resolve(roots or (log.parent,),f'bank_{name}.json')
            if manifest.exists():
                bank = json.loads(manifest.read_bytes())
                assert bank['sha256']==entry['sha256']
                assert bank['args']['layer']==entry['layer']
                matched.append(bank)
        common['bank_hashes_verified'] = len(matched)
        if len(matched)==40:
            assert sum(sum(b['payload'].values()) for b in matched)==expert
            common['bank_files_bytes'] = sum(b['bytes'] for b in matched)
            common['ratio_files'] = 32220119040/common['bank_files_bytes']
    for total in all_of('total'):
        docs = [r for r in all_of('dev') if r['corpus']==total['corpus']]
        assert len({r['id'] for r in docs})==len(docs)
        n = sum(r['targets'] for r in docs)
        assert total['targets']==n and n>0
        assert math.isclose(total['nll'],sum(r['nll'] for r in docs))
        ppl = math.exp(sum(r['nll'] for r in docs)/n)
        assert math.isclose(total['ppl'],ppl)
        assert math.isclose(total['accuracy'],sum(r['correct'] for r in docs)/n)
        common[total['corpus']+'_ppl'] = ppl
    if all_of('sql'):
        sql, = all_of('sql')
        assert sql['n']==len(sql['rows'])>0
        assert math.isclose(sql['accuracy'],sql['correct']/sql['n'])
        assert sql['correct']==sum(r['correct'] for r in sql['rows'])
        common['sql_correct'] = sql['correct']
        common['sql_n'] = sql['n']
    expected_corpora = ['pilot','prose'] if a['prose'] else ['pilot']
    ready = [r['corpus'] for r in all_of('total')]==expected_corpora and bool(all_of('sql'))==a['sql']
    if not ready:
        print(log.name,'incomplete quality evaluation',file=sys.stderr)
        assert not all_of('bench')
        return
    for ctx in a['contexts']:
        trials = [r for r in all_of('bench') if r['context']==ctx]
        if not trials:
            print(log.name,ctx,'no measured trials',file=sys.stderr)
            continue
        assert len(trials)<=a['repeats']
        assert [r['rep'] for r in trials]==list(range(len(trials)))
        assert all(r['cache_tokens']==ctx+a['decode'] and len(r['generated'])==a['decode']+1 for r in trials)
        yield dict(**common,context=ctx,n=len(trials),complete=len(trials)==a['repeats'],
                   last_utc_ns=trials[-1].get('utc_ns'),
                   max_device_snapshot=max(r['physical_used'] for r in trials),
                   device_total=weights['total'],
                   sequences=len({tuple(r['generated']) for r in trials}),
                   prefill_s=median(r['prefill'] for r in trials),
                   ttft_s=median(r['ttft'] for r in trials),decode_ms=median(r['decode_ms'] for r in trials),
                   peak=max(r['peak_allocated'] for r in trials),reserved=max(r['peak_reserved'] for r in trials),
                   cache_cuda=max(r['cache_storage']['cuda:0'] for r in trials),
                   cache_cpu=max(r['cache_storage'].get('cpu',0) for r in trials),
                   wddm_dedicated=max(((r.get('wddm') or {}).get('dedicated') or 0 for r in trials)) or None,
                   wddm_shared=max(((r.get('wddm') or {}).get('shared') or 0 for r in trials)) or None)


if __name__=='__main__':
    roots = tuple(map(Path,sys.argv[1:]))
    results = [r for path in logs(roots) for r in validate(path,roots)]
    if results:
        w = csv.DictWriter(sys.stdout,list(dict.fromkeys(k for r in results for k in r)),lineterminator='\n')
        w.writeheader()
        w.writerows(results)
