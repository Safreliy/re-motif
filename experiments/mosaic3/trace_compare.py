"""Summarize first mismatching fingerprints in validation-only device traces."""
import argparse
import gzip
import json
from pathlib import Path


def first(left,right):
    if not len(left['trace'])==len(right['trace'])==200:
        raise ValueError('incomplete trace')
    changes = {}
    for key in ('weights','logits','loss','grad','addr','routes'):
        changes[key] = next((a['step'] for a,b in zip(left['trace'],right['trace']) if a[key]!=b[key]),None)
    same = {key:left[key]==right[key] for key in ('support','query','bank','defs','initial')}
    initial = {key:left['initial'][key]==right['initial'][key] for key in ('addr','routes')}
    initial.update({k:h==right['initial']['weights'][k] for k,h in left['initial']['weights'].items()})
    return dict(same=same,initial=initial,same_support_order=left['support']['ids']==right['support']['ids'],
                same_support_pixels=left['support']['pooled']==right['support']['pooled'],
                first_change=changes,matched_predictions=sum(a==b for a,b in zip(left['pred'],right['pred'])))


def summarize(cpu,gpu=None):
    z = dict(cpu_torch=cpu['torch'],grouping=first(cpu['host_split'],cpu['host_group']),
             cpu_fusion=first(cpu['host_group'],cpu['host_fused']))
    if gpu is not None:
        z.update(gpu_torch=gpu['torch'],cpu_gpu=first(cpu['host_split'],gpu['native_fused']),
                 different_devices_both_split=first(cpu['host_split'],gpu['host_split']),
                 different_devices_both_fused=first(cpu['host_fused'],gpu['host_fused']),
                 gpu_pool=first(gpu['native_fused'],gpu['host_fused']),
                 gpu_group_and_fusion=first(gpu['host_split'],gpu['host_fused']))
    return z


def read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('cpu',type=Path)
    p.add_argument('--gpu',type=Path)
    args = p.parse_args()
    print(json.dumps(summarize(read(args.cpu),read(args.gpu) if args.gpu else None),
                     sort_keys=True,indent=2))
