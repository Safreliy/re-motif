"""Independent CPU witness for pinned teacher captures. No model19 imports."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import torch


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def check(value, what):
    if not value:
        raise ValueError(what)


def e4m3(b):
    sign = -1 if b & 128 else 1
    exp, frac = divmod(b & 127, 8)
    if exp == 15 and frac == 7:
        return float('nan')
    if exp == 0:
        return sign * frac / 512
    return sign * (1 + frac / 8) * 2 ** (exp-7)


LUT = torch.tensor([e4m3(i) for i in range(256)], dtype=torch.float32)


class Raw:
    def __init__(self, root):
        self.root = root
        self.files = json.loads((root/'model.safetensors.index.json').read_bytes())['weight_map']
        self.headers = {}
        self.trace = {}

    def load(self, key, dtype, shape):
        name = self.files[key]
        check(re.fullmatch(r'model-\d{5}-of-00033\.safetensors', name), name)
        with (self.root/name).open('rb') as f:
            if name not in self.headers:
                size = int.from_bytes(f.read(8),'little')
                check(0 < size < 100_000_000, name)
                self.headers[name] = (8 + size, json.loads(f.read(size)))
            start, header = self.headers[name]
            item = header[key]
            check(item['dtype'] == dtype and item['shape'] == list(shape), key)
            lo, hi = item['data_offsets']
            check(hi-lo == math.prod(shape)*{'F32':4,'BF16':2,'F8_E4M3':1}[dtype], key)
            f.seek(start+lo)
            data = f.read(hi-lo)
            check(len(data) == hi-lo, key)
        self.trace[key] = dict(file=name, offset=start+lo, n=len(data),
                               sha256=hashlib.sha256(data).hexdigest())
        typ = {'F32':torch.float32,'BF16':torch.bfloat16,'F8_E4M3':torch.uint8}[dtype]
        return torch.frombuffer(bytearray(data),dtype=typ).reshape(shape)

    def projection(self, key, m, n):
        scale = self.load(key+'_scale_inv','F32',(m//128,n//128))
        check(torch.isfinite(scale).all() and scale.min() >= 0, key)
        bits = self.load(key,'F8_E4M3',(m,n))
        weight = LUT[bits.long()] * scale.repeat_interleave(128,0).repeat_interleave(128,1)
        check(torch.isfinite(weight).all(), key)
        return weight.bfloat16().float()


def rounded(x):
    return x.bfloat16().float()


def rel(x,y):
    return float((x-y).norm()/y.norm().clamp_min(1e-20))


def inspect(raw, tokenizer, layer, split, manifest):
    data = Path('data')
    source = data/f'{split}.jsonl'
    check(digest(source) == manifest['files'][split]['sha256'], split)
    docs = {str(r['id']):r for r in map(json.loads,source.read_bytes().split(b'\n')[:-1])}
    path = data/f'L{layer:02}_{split}.pt'
    a = torch.load(path,weights_only=True,map_location='cpu')
    n = len(a['doc'])
    check(n and a['layer']==layer, path)
    for k,shape in dict(x=(n,2048),y=(n,8,2048),p=(n,8),ids=(n,8),pos=(n,),token=(n,)).items():
        check(a[k].shape==shape and torch.isfinite(a[k]).all(), k)
    x, y, p, ids = a['x'].float(), a['y'], a['p'], a['ids']
    check(a['x'].dtype == y.dtype == torch.bfloat16 and ids.dtype == torch.long, 'dtype')
    check(ids.min()>=0 and ids.max()<256 and ids.sort().values.diff().min()>0, 'routes')
    check(p.min()>=0 and p.sum(1).min()>0, 'probability')
    tokens = []
    offset = 0
    used = list(dict.fromkeys(a['doc']))
    for doc in used:
        r = docs[str(doc)]
        check(r['split']==split and hashlib.sha256(r['text'].encode()).hexdigest()==r['sha256'], doc)
        seq = tokenizer.encode(r['text'],add_special_tokens=False).ids[:256]
        end = offset+len(seq)
        check(a['doc'][offset:end]==[doc]*len(seq) and a['token'][offset:end].tolist()==seq
              and a['pos'][offset:end].tolist()==list(range(len(seq))), doc)
        tokens.append(hashlib.sha256(bytes(torch.tensor(seq,dtype=torch.int32).view(torch.uint8))).hexdigest())
        offset = end
    check(offset==n, 'token count')
    prefix = f'model.language_model.layers.{layer}.mlp.'
    router = raw.load(prefix+'gate.weight','BF16',(256,2048)).float()
    z = x @ router.T
    route = {}
    for kind, logits in [('fp32',z),('bf16',rounded(z))]:
        overlap = (logits.topk(8).indices.unsqueeze(2)==ids.unsqueeze(1)).any(2).float().mean()
        probs = logits.gather(1,ids).softmax(1)
        route[kind] = dict(overlap=float(overlap), normalized_softmax_rel=rel(rounded(probs),p))
    rows = []
    for j in sorted({0,n//2,n-1}):
        pred = []
        for i in ids[j].tolist():
            key = prefix+f'experts.{i}.'
            g = raw.projection(key+'gate_proj.weight',512,2048)
            u = raw.projection(key+'up_proj.weight',512,2048)
            d = raw.projection(key+'down_proj.weight',2048,512)
            gate = rounded(g@x[j])
            h = rounded(rounded(gate*gate.sigmoid())*rounded(u@x[j]))
            pred.append(rounded(d@h))
        pred = torch.stack(pred)
        target = y[j].float()
        rows.append(dict(index=j, ids=ids[j].tolist(),
                         expert_rel=[rel(v,w) for v,w in zip(pred,target)],
                         moe_rel=rel(p[j]@pred,p[j]@target)))
    return dict(split=split,sha256=digest(path),tokens=n,docs=used,sequence_sha=tokens,
                routes=route,p_sum_max_delta=float((p.sum(1)-1).abs().max()),samples=rows)


def main():
    from tokenizers import Tokenizer
    parser = argparse.ArgumentParser()
    parser.add_argument('--layer',type=int,default=0)
    parser.add_argument('--splits',nargs='+',choices=['train','calibration','dev'],
                        default=['train','calibration','dev'])
    args = parser.parse_args()
    torch.set_num_threads(3)
    model = Path('model')
    tok = Tokenizer.from_file(str(model/'tokenizer.json'))
    tok.no_padding()
    tok.no_truncation()
    raw = Raw(model)
    manifest = json.loads(Path('summaries/pilot.json').read_bytes())
    reports = [inspect(raw,tok,args.layer,s,manifest) for s in args.splits]
    seq = [h for r in reports for h in r['sequence_sha']]
    check(len(seq)==len(set(seq)), 'duplicate token sequences')
    result = dict(layer=args.layer, torch=str(torch.__version__), tokenizer=digest(model/'tokenizer.json'),
                  splits=reports,trace=raw.trace)
    out = Path(f'summaries/audit_L{args.layer:02}.json')
    out.write_text(json.dumps(result,allow_nan=False),encoding='utf8')
    print(out,len(raw.trace),max(max(s['expert_rel']) for r in reports for s in r['samples']))


if __name__ == '__main__':
    main()
