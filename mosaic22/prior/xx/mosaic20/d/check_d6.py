"""Early D6 v3 budget audit. CUDA payload inferred from int64 index expansion."""
from pathlib import Path
import hashlib
import json
import sys


def base(bits):
    assert len(bits)==256 and set(bits)<={0,2,3,4,5,6}
    return sum(393216*b+49153 for b in bits if b)


def audit(root,layer):
    def read(name):
        path = root/name
        if not path.is_file():
            folder = 'controls/metrics/mixed' if name.startswith('control_') else 'a/results/d6'
            path = root/folder/name
        return json.loads(path.read_bytes())
    c = read(f'control_L{layer:02}_251666432.json')
    dp = c['rows']['dp6']
    assert dp['bytes']==base(dp['bits'])
    out = dict(layer=layer,dp6=dp['moe_nmse'],dp6_cuda=dp['packed_moe_nmse'],
               dp6_bytes=dp['bytes'],train_sha=c['train_sha'],dev_sha=c['dev_sha'])
    for key,tag in [('shared','d6'),('private','d6p')]:
        d = read(f'a_{tag}L{layer}.json')
        a,h = d['args'],d['hybrid']
        assert a['seed']==2001 and a['width']==1 and a['own']==2 and not a['rank']
        assert d['train_sha']==c['train_sha'] and d['dev_sha']==c['dev_sha']
        links = 256*(a['own']+a['cross'])
        matrices = 3*2048*2*256*a['own']
        assert matrices+4*links==d['payload']
        assert d['total_bytes']==d['payload']+base(h['bits'])
        resident = matrices+10*links+base(h['bits'])
        out[key] = dict(nmse=d['combined_packed'][1],serialized_payload=d['total_bytes'],
                        expected_cuda=resident,margin=c['budget']-resident,
                        bits_sha=hashlib.sha256(bytes(h['bits'])).hexdigest(),
                        checkpoint=d['sha256'])
    out['same_base'] = out['shared']['bits_sha']==out['private']['bits_sha']
    for ref in ('private','dp6'):
        target = out[ref]['nmse'] if ref=='private' else out[ref]
        out['vs_'+ref] = 100*(out['shared']['nmse']/target-1)
    return out


if __name__=='__main__':
    root = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]
    print(json.dumps([audit(root,i) for i in (0,20,39)],indent=2))
