"""Keep token IDs, observed cache, and timing for each measured continuation."""
import csv
import sys
from pathlib import Path
from .network_audit import logs,latest


def rows(roots):
    for path in logs(roots):
        events = latest(path)
        if not events or events[0]['args']['depth']!=40:
            continue
        for event in events:
            if event['event']=='loaded':
                base = event['wddm']['shared']
            if event['event']=='prompt':
                prompt = event
            if event['event']!='bench':
                continue
            n = event['context']
            tokens = event['generated']
            seen = event['cache_tokens']
            assert all(0<=t<248320 for t in tokens) and seen==n+len(tokens)-1
            kv = 10*2*2*256*2*seen
            assert event['pid']==prompt['pid'] and prompt['tokens']>=n
            yield dict(tag=events[0]['args']['tag'],pid=event['pid'],context=n,rep=event['rep'],
                       prompt_id=prompt['id'],prompt_sha256=prompt['sha256'],
                       tokens=' '.join(map(str,tokens)),prefill_s=event['prefill'],ttft_s=event['ttft'],
                       step_ms=event['decode_ms'],tokens_s=1000/event['decode_ms'],kv_bf16=kv,
                       cuda_free_end=event['total']-event['physical_used_end'],
                       shared=event['wddm']['shared'],shared_delta=event['wddm']['shared']-base,
                       cache_other=event['cache_storage']['cuda:0']-kv)


if __name__=='__main__':
    results=list(rows(list(map(Path,sys.argv[1:]))))
    writer=csv.DictWriter(sys.stdout,results[0],lineterminator='\n')
    writer.writeheader()
    writer.writerows(results)
