"""Inventory and prospective packed storage. No tensor data read."""
import argparse
import collections
import csv
import gzip
import json
import math
from pathlib import Path
import struct
import sys


def headers(root):
    if root.is_file():
        with gzip.open(root) as f:
            yield from json.load(f).values()
    else:
        index = json.loads((root/'model.safetensors.index.json').read_bytes())
        for shard in sorted(set(index['weight_map'].values())):
            with (root/shard).open('rb') as f:
                size, = struct.unpack('<Q', f.read(8))
                assert size <= 100000000
                header = json.loads(f.read(size))
            header.pop('__metadata__', None)
            assert all(index['weight_map'][k] == shard for k in header)
            yield header


def inventory(root):
    sizes = collections.Counter()
    seen = set()
    for header in headers(root):
        for name, t in header.items():
            assert name not in seen
            seen.add(name)
            lo, hi = t['data_offsets']
            shape = t['shape']
            if name.startswith(('mtp.', 'model.visual.')):
                group = 'excluded'
            elif '.mlp.experts.' in name:
                group = 'experts'
            elif '.ngram_embedding.' in name:
                group = 'ple'
            elif name in ('lm_head.weight', 'model.language_model.embed_tokens.weight'):
                group = name.split('.')[-2]
            elif len(shape) == 2 and min(shape) >= 256 and shape[-1] % 128 == 0 and '.mlp.gate.' not in name:
                group = 'dense'
            else:
                group = 'fixed'
            if group in ('experts', 'ple') and 'weight_scale' in name:
                group += '_scale'
            sizes[group] += hi-lo
            if group in ('experts', 'ple', 'dense', 'lm_head', 'embed_tokens'):
                assert shape[-1] % 128 == 0 and hi-lo == math.prod(shape)*(1 if group in ('experts','ple') else 2)
    assert sizes['experts'] == 40*256*3*2048*512
    assert sizes['experts_scale'] == sizes['experts']//4096
    assert sizes['ple'] == 128*1250028*128
    if root.is_dir():
        index = json.loads((root/'model.safetensors.index.json').read_bytes())
        assert seen == index['weight_map'].keys()
        assert sum(sizes.values()) == index['metadata']['total_size']
    return sizes


def budget(s, e, p, d, context):
    # Symmetric, one BF16 scale per 128 consecutive weights.
    out = dict(context=context, expert_bits=e, ple_bits=p, dense_bits=d,
               fixed=s['fixed'], excluded=s['excluded'])
    for key, bits, original in [('experts',e,8),('ple',p,8),('dense',d,16),
                                ('lm_head',d,16),('embed_tokens',d,16)]:
        n = s[key]*8//original
        out[key] = n*bits//8
        out[key+'_scale'] = s[key+'_scale'] if original == bits else n//128*2
    out['storage'] = sum(v for k,v in out.items() if k in s and k != 'excluded' or k.endswith('_scale'))
    out['kv'] = 10*2*2*256*context*2
    out['recurrent'] = 30*32*128*128*4
    out['conv'] = 31*8192*4*2
    out['remaining_before_indexer_workspace_runtime'] = 16*2**30-sum(out[k] for k in ('storage','kv','recurrent','conv'))
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    s = inventory(parser.parse_args().root)
    print(s, file=sys.stderr)
    rows = [budget(s,e,p,d,c) for e,p,d in
            [(8,8,16),(4,4,4),(3,2,4),(2,2,4),(2,1,4),(2,1,8)]
            for c in (2048,8192)]
    writer = csv.DictWriter(sys.stdout, list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
