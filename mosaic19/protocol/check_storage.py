"""Recompute proposed text-only storage from logical shapes; independent of offsets and inference code."""
from collections import Counter
import csv
import gzip
import json
import math
from pathlib import Path
import sys


def elements(archive):
    totals = Counter()
    with gzip.open(archive) as stream:
        for tensors in json.load(stream).values():
            for key, t in tensors.items():
                if not key.startswith(('model.language_model.', 'lm_head.')):
                    continue
                n = math.prod(t['shape'])
                b = n * dict(BF16=2, F8_E4M3=1, F32=4, I64=8)[t['dtype']]
                start, end = t['data_offsets']
                if b != end-start:
                    raise ValueError(key)
                totals['source_bytes'] += b
                if 'weight_scale' in key:
                    continue
                if '.experts.' in key:
                    totals['e'] += n
                elif 'ngram_embedding.shard_' in key:
                    totals['p'] += n
                elif any(s in key for s in (
                    'lm_head.', 'embed_tokens.', '.input_mix_weight_', '.shared_expert.',
                    '.in_proj_qkv.', '.in_proj_z.', '.out_proj.', '.index_qk_proj.',
                    '.o_proj.', '.q_proj.', '.k_proj.', '.v_proj.', '.key_proj.', '.value_proj.'
                )):
                    totals['d'] += n
                else:
                    totals['fixed_bytes'] += b
    return totals


def size(counts, e, p, d):
    if (e,p,d)==(8,8,16):
        return counts['source_bytes']
    total = counts['fixed_bytes']
    for name,bits in zip('epd',(e,p,d)):
        groups, remainder = divmod(counts[name],128)
        if remainder or bits >= 16:
            raise ValueError('expected full groups of 128 low-bit values')
        total += groups*(16*bits+2)
    return total


if __name__ == '__main__':
    counts = elements(Path(sys.argv[1]))
    print(counts)
    with open(sys.argv[2],newline='') as stream:
        for row in csv.DictReader(stream):
            bits = tuple(int(row[k+'_bits']) for k in ('expert','ple','dense'))
            actual = size(counts,*bits)
            if int(row['storage']) != actual:
                raise ValueError((row,actual))
            print(bits,actual)
