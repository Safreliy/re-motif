"""Reconcile every downloaded shard, safetensors interval, and index key with verified LFS logs."""
import json,hashlib,math,re
from pathlib import Path
from collections import Counter

def main():
    root=Path('model')
    meta=json.loads(Path('meta.json').read_bytes())
    assert meta['sha']=='96ea0a8503cae69ab63ba4710bce595e50d2998e'
    expected={x['rfilename']:x for x in meta['siblings'] if x['rfilename'].endswith('.safetensors')}
    verified={}
    for line in Path('host.log').read_text(errors='replace').splitlines():
        m=re.fullmatch(r'verified ([\w./-]+) (\d+) ([a-f0-9]{64})',line)
        if m: verified[m[1]]=(int(m[2]),m[3])
    index=json.loads((root/'model.safetensors.index.json').read_bytes())['weight_map']
    seen={}
    shards=[]
    totals=Counter()
    assert len(expected)==33 and set(expected)==set(index.values())
    for name,info in sorted(expected.items()):
        path=root/name
        size=path.stat().st_size
        assert verified[name]==(size,info['lfs']['sha256']) and size==info['size']
        with path.open('rb') as handle:
            n=int.from_bytes(handle.read(8),'little')
            assert 0<n<100_000_000
            raw=handle.read(n)
        tensors=json.loads(raw)
        tensors.pop('__metadata__',None)
        cursor=0
        for key,item in sorted(tensors.items(),key=lambda pair:pair[1]['data_offsets']):
            start,end=item['data_offsets']
            assert start==cursor and end>=start and key not in seen
            assert index[key]==name
            dtype=item['dtype']
            bits=8 if dtype.startswith('F8') else int(re.search(r'\d+',dtype)[0])
            assert (end-start)*8==math.prod(item['shape'])*bits
            totals[dtype]+=end-start
            cursor=end
            seen[key]=name
        assert cursor+8+n==size
        shards.append(dict(path=path.as_posix(),bytes=size,keys=len(tensors),sha256=verified[name][1],
                           header_bytes=n+8,header_sha256=hashlib.sha256(raw).hexdigest()))
    assert seen==index and sum(s['bytes'] for s in shards)==60165780266
    result=dict(revision=meta['sha'],keys=len(seen),payload_by_dtype=totals,shards=shards)
    Path('summaries/ops_source.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__': main()
