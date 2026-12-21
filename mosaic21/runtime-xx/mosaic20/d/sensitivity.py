"""One-component perturbations on the exact teacher trajectory, calibration only."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from torch import nn
from tokenizers import Tokenizer

from mosaic19.model19.teacher import Teacher
from mosaic19.inference.packed import Experts, Packed
from mosaic19.inference.scoring import check_document
from mosaic19.ple import encode, decode


def inputs(root, model, docs, length):
    tok = Tokenizer.from_file(str(model/'tokenizer.json'))
    tok.no_padding()
    tok.no_truncation()
    for folder in ['data', 'prose/data']:
        lines = (root/folder/'calibration.jsonl').read_text('utf-8-sig').splitlines()
        for line in lines[:docs]:
            doc = json.loads(line)
            check_document(doc, 'calibration')
            ids = torch.tensor([tok.encode(doc['text'], add_special_tokens=False).ids[:length]])
            yield ids, dict(id=doc['id'], domain=doc['domain'], tokens=ids.numel(),
                            sha256=hashlib.sha256(ids.int().numpy().tobytes()).hexdigest())


def energy(x):
    return x.float().square().sum().item()


def size(module):
    return sum(x.nbytes for x in list(module.parameters()) + list(module.buffers()))


def candidates(layer):
    if layer.ple is not None:
        table = layer.ple.ple_embedding.ngram_embedding
        for b in [1, 2]:
            hook = table.register_forward_hook(lambda m, args, y: decode(*encode(y,b),b))
            yield f'ple{b}', None
            hook.remove()
    dense = [(m, name, child) for m in layer.modules() for name, child in m.named_children()
             if isinstance(child, nn.Linear) and min(child.weight.shape)>=256 and name!='gate']
    for b in [3,4,5]:
        for m,name,child in dense:
            assert child.bias is None
            setattr(m,name,Packed(child.weight,b))
        yield f'dense{b}', sum(size(getattr(m,name)) for m,name,_ in dense)
        for m,name,child in dense:
            setattr(m,name,child)
    ex = layer.mlp.experts
    for b in [2,3]:
        layer.mlp.experts = Experts(ex.gate_up_proj,ex.down_proj,b)
        yield f'experts{b}', size(layer.mlp.experts)
        layer.mlp.experts = ex


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=Path('E:/MosaicXIX'))
    p.add_argument('--depth', type=int, default=40)
    p.add_argument('--docs', type=int, default=2)
    p.add_argument('--length', type=int, default=256)
    p.add_argument('--tag', default='d_local')
    a = p.parse_args()
    assert 1<=a.depth<=40 and a.tag.isidentifier()
    torch.manual_seed(19)
    start = time.monotonic()
    out = Path('summaries')/(a.tag+'.jsonl')
    def emit(**row):
        line = json.dumps(dict(seconds=time.monotonic()-start, **row), allow_nan=False)
        with out.open('a', encoding='utf8') as f:
            print(line,file=f)
        print(line,flush=True)
    model = a.root/'model'
    teacher = Teacher(model)
    docs, meta = zip(*inputs(a.root,model,a.docs,a.length))
    h = [teacher.embed(ids) for ids in docs]
    emit(seed=19, docs=meta, depth=a.depth)
    for i in range(a.depth):
        layer = teacher.layer(i)
        def run():
            return [teacher.step(layer,x,ids) for x,ids in zip(h,docs)]
        ref = run()
        values = {}
        for name,nbytes in candidates(layer):
            err = [energy(y.float()-r.float()) for y,r in zip(run(),ref)]
            values[name] = dict(sse=err, bytes=nbytes)
        emit(layer=i, output=list(map(energy,ref)),
             delta=[energy(x.float()-r.float()) for x,r in zip(h,ref)],
             variants=values, peak=torch.cuda.max_memory_allocated())
        h = ref
        del layer


if __name__=='__main__':
    main()
