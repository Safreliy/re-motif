"""Verify mirrored GPU inventory against the independent XIX reference and the download registry."""
import argparse
from collections import Counter
import gzip
import json
import math
from pathlib import Path
import re
from .verify_selection import require


def check(root,ref,complete):
    inventory = json.loads((ref/'qwen4-inventory.json').read_bytes())
    source = json.loads((root/'ops_source.json').read_bytes())
    revision = '96ea0a8503cae69ab63ba4710bce595e50d2998e'
    require(source['revision']==inventory['revision']==revision,'revision')
    index = json.loads(gzip.decompress((ref/'qwen4-index.json.gz').read_bytes()))['weight_map']
    headers = json.loads(gzip.decompress((ref/'qwen4-tensor-headers.json.gz').read_bytes()))
    logged = {r['path']:r for r in map(json.loads,(root/'registry.jsonl').read_bytes().splitlines())
              if r.get('kind')=='verified_download'}
    shards = {r['path']:r for r in source['shards']}
    require(len(shards)==len(source['shards'])==len(headers)==len(inventory['shards'])==33,'shard count')
    totals = Counter()
    count = 0
    mapped = {}
    for r in inventory['shards']:
        name = r['filename']
        key = 'model/'+name
        s = shards[key]
        require(s['header_sha256']==r['header_sha256'] and s['header_bytes']==8+r['header_bytes'],name)
        require(s['bytes']==r['file_bytes'] and len(headers[name])==s['keys']==r['tensor_count'],name)
        require(re.fullmatch('[0-9a-f]{64}',s['sha256']),name)
        if key in logged:
            require(all(logged[key][k]==s[k] for k in ('bytes','sha256')),name)
            count += 1
        end = 0
        for tensor,meta in sorted(headers[name].items(),key=lambda x:x[1]['data_offsets'][0]):
            lo,hi = meta['data_offsets']
            require(lo==end and tensor not in mapped,tensor)
            end = hi
            dtype = meta['dtype']
            require(hi-lo==math.prod(meta['shape'])*dict(F8_E4M3=1,BF16=2,I64=8,F32=4)[dtype],tensor)
            totals[dtype] += hi-lo
            mapped[tensor] = name
        require(end==r['tensor_bytes']==s['bytes']-s['header_bytes'],name)
    require(index==mapped and len(index)==source['keys']==inventory['tensor_count'],'index')
    require(totals==source['payload_by_dtype'] and sum(totals.values())==inventory['tensor_bytes'],'bytes')
    if complete:
        require(count==33,'incomplete registry')
    return dict(revision=revision,keys=len(index),shards=len(shards),registry_matched=count,
                payload=sum(totals.values()),by_dtype=totals,files=sum(s['bytes'] for s in shards.values()),
                headers_including_lengths=sum(s['header_bytes'] for s in shards.values()))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('summaries',type=Path)
    parser.add_argument('reference',type=Path)
    parser.add_argument('--partial-registry',action='store_true')
    args = parser.parse_args()
    print(json.dumps(check(args.summaries,args.reference,not args.partial_registry),indent=2))
