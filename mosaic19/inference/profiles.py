"""Summarize real forced continuations, excluding incomplete attempts and warmups."""
import csv
from .network_audit import latest
from pathlib import Path
import sys


def summarize(root):
    for file in sorted(root.glob('infer_*.jsonl')):
        events = latest(file)
        if not events or events[-1]['event']!='partial':
            continue
        args = events[0]['args']
        if not args.get('profile_chunks'):
            continue
        assert [r['layer'] for r in events if r['event']=='layer']==list(range(args['depth']))
        measured = [(r['context'],r['chunk'],r['rep']) for r in events if r['event']=='forced' and r['rep']>=0]
        assert measured==[(ctx,ch,i) for ctx in args['contexts'] for ch in args['profile_chunks'] for i in range(args['repeats'])]
        loaded = next(r for r in events if r['event']=='loaded')
        prompt = next(r for r in events if r['event']=='prompt')
        checks = [r for r in events if r['event']=='attn_check']
        if args.get('check_attn'):
            assert checks
        for row in events:
            if row['event']!='forced' or row['rep']<0:
                continue
            assert row['seen']==row['context']+args['decode']
            assert row['pid']==loaded['pid']==prompt['pid']
            yield dict(tag=args['tag'],pid=row['pid'],depth=args['depth'],context=row['context'],
                       chunk=row['chunk'],rep=row['rep'],id=prompt['id'],seen=row['seen'],
                       prompt_sha256=prompt['sha256'],ple_bits=args['ple'],ple_cpu=loaded['ple_cpu_bytes'],
                       sliced=args.get('sliced_attn',False),eager_decode=args.get('eager_decode',False),
                       max_attn_rel_l2=max((r['rel_l2'] for r in checks),default=None),
                       prefill_s=row['prefill'],forced_ms=row['step_ms'],rms=row['rms'],
                       weights=loaded['registered_cuda'],cache_gpu=row['cache_storage']['cuda:0'],
                       cache_cpu=row['cache_storage'].get('cpu',0),peak=row['peak_allocated'],
                       reserved=row['peak_reserved'],physical_after=row['physical_used'],
                       wddm_dedicated=row['wddm']['dedicated'],wddm_shared=row['wddm']['shared'])


if __name__=='__main__':
    rows = list(summarize(Path(sys.argv[1])))
    w = csv.DictWriter(sys.stdout,rows[0].keys(),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
