"""Compare routed replacements with a streaming BF16 teacher and exact CPU PLE."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import time

import torch
from mosaic19.model19.network import digest
from .branches import run_layers
from mosaic19.model19.metrics import score


class RoutedOutput(torch.nn.Module):
    """Preserve the native residual dtype even for banks accumulating in FP32."""
    def __init__(self, bank):
        super().__init__()
        self.bank = bank

    def forward(self, x, ids, p):
        mix = self.bank(x, ids, p)
        if mix.shape != x.shape:
            raise ValueError((mix.shape,x.shape))
        return mix.to(dtype=x.dtype)


def make_bank(change, index, source):
    name = change['factory']
    module, fn = name.rsplit('.', 1)
    if module.split('.')[0] not in ('a','b','c','controls','d') or fn != 'factory':
        raise ValueError(name)
    factory = getattr(importlib.import_module('mosaic20.' + module), fn)
    # Permit factory calibration with ordinary torch tensors before inference.
    with torch.inference_mode(False):
        return RoutedOutput(factory(change, index, source)).eval()


def plans(path):
    raw = json.loads(path.read_bytes())
    if 'teacher' in raw:
        raise ValueError('teacher is reserved')
    for name, plan in raw.items():
        if not plan or any(str(int(k)) != k or not 0 <= int(k) < 40 for k in plan):
            raise ValueError(name)
        if any('ple' in c or 'factory' not in c for c in plan.values()):
            raise ValueError('Expected routed replacements')
    return {name:{int(k):v for k,v in p.items()} for name,p in raw.items()}


def examples(path, tok, split, limit):
    seen = set()
    counts = {}
    for line in path.read_text('utf-8-sig').splitlines():
        row = json.loads(line)
        if row['split'] != split or row['id'] in seen:
            raise ValueError(row['id'])
        seen.add(row['id'])
        domain = row['domain']
        counts[domain] = counts.get(domain,0)+1
        if limit and counts[domain] > limit:
            continue
        key = 'prompt' if 'choices' in row else 'text'
        tokens = tok.encode(row[key], add_special_tokens=False).ids
        if key == 'text':
            tokens = tokens[:256]
        elif len(row['choices']) != 4 or len(tokens) > 2048:
            raise ValueError(row['id'])
        if len(tokens) < 2:
            raise ValueError(row['id'])
        yield row, torch.tensor([tokens])


def batches(documents, size):
    """Group only equal-length examples. Never pad, concatenate contexts or drop tails."""
    if size < 1:
        raise ValueError(size)
    buckets = {}
    positions = []
    chunks = []
    for ids in documents:
        length = ids.size(1)
        if length not in buckets or len(chunks[buckets[length]]) == size:
            buckets[length] = len(chunks)
            chunks.append([])
        index = buckets[length]
        positions.append((index,len(chunks[index])))
        chunks[index].append(ids)
    return [torch.cat(c,dim=0) for c in chunks], positions


@torch.inference_mode()
def evaluate(args):
    from tokenizers import Tokenizer
    from mosaic19.model19.teacher import Teacher
    torch.manual_seed(args.seed)
    config = plans(args.plan)
    seeds = json.loads(args.model_seeds)
    if not set(seeds) <= set(config):
        raise ValueError('unknown seeded model')
    tok = Tokenizer.from_file(str(args.model/'tokenizer.json'))
    tok.no_padding()
    tok.no_truncation()
    examples_list = list(examples(args.input,tok,args.split,args.limit))
    rows, documents = zip(*examples_list)
    if args.sql_extra:
        if (args.split!='test' or args.input.name!='sql_extra.jsonl' or len(rows)!=20 or
                len({r['group'] for r in rows})!=20 or
                any(r['domain']!='sql' or 'choices' in r for r in rows)):
            raise ValueError('expected 20 independent SQL test documents')
    elif any('choices' not in r and ids.numel()!=256 for r,ids in examples_list):
        raise ValueError('expected 256 tokens per primary PPL example')
    chunks, positions = batches(documents,args.batch)
    tokens = [tok.encode(c, add_special_tokens=False).ids for c in 'ABCD']
    if not all(len(t)==1 for t in tokens):
        raise ValueError(tokens)
    letters = [t[0] for t in tokens]
    start = time.perf_counter()
    print(json.dumps(dict(input_sha256=digest(args.input),plan_sha256=digest(args.plan),
                          docs=len(rows),letters=letters,seed=args.seed,batch=args.batch,
                          input_tokens=sum(t.numel() for t in documents),
                          targets=sum(1 if 'choices' in r else t.numel()-1 for r,t in examples_list),
                          batches=len(chunks),max_tokens=max(t.numel() for t in chunks),
                          layers={k:list(p) for k,p in config.items()})),flush=True)
    teacher = Teacher(str(args.model))

    def log(layer):
        print(json.dumps(dict(layer=layer,seconds=time.perf_counter()-start,
                              peak=torch.cuda.max_memory_allocated())),flush=True)

    states = run_layers(teacher,chunks,config,make_bank,log)
    head_start = time.perf_counter()
    mixer, head = teacher.mixer(), teacher.head()
    torch.cuda.synchronize()
    scoring_start = time.perf_counter()
    tmp = args.output.with_suffix('.partial')
    with tmp.open('w',encoding='utf8') as f:
        for j,(row,ids) in enumerate(examples_list):
            base = {k:row[k] for k in ('id','domain','split','group') if k in row}
            base['input_tokens'] = ids.numel()
            base.update(token_sha256=hashlib.sha256(ids.int().numpy().tobytes()).hexdigest())
            base.setdefault('group',str(row['id']))
            index, offset = positions[j]
            hidden = {k:mixer(batch[index][offset:offset+1].to(teacher.device))
                      for k,batch in states.items()}
            if 'choices' in row:
                metrics = {}
                for name,h in hidden.items():
                    logits = head(h[:,-1])[0,letters].float()
                    pred = int(logits.argmax())
                    metrics[name] = dict(pred=pred,correct=int(pred==row['answer']),logits=logits.tolist())
            else:
                if args.sql_extra:
                    base['secondary'] = 'sql_extra'
                else:
                    base['id'] = int(row['id'])
                metrics = score(head,hidden,ids.to(teacher.device))
                for values in metrics.values():
                    values['nll_sum'] = values['nll']
                    values['nll'] /= values['targets']
            for name, values in metrics.items():
                print(json.dumps(dict(**base,model=name,seed=seeds.get(name),**values),allow_nan=False),file=f)
    tmp.replace(args.output)
    print(json.dumps(dict(sha256=digest(args.output),seconds=time.perf_counter()-start,
                          head_load_s=scoring_start-head_start,
                          scoring_s=time.perf_counter()-scoring_start)),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('input',type=Path)
    parser.add_argument('plan',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--model',type=Path,default=Path(r'E:\MosaicXIX\model'))
    parser.add_argument('--limit',type=int,default=0,help='documents per domain, dev only')
    parser.add_argument('--seed',type=int,default=2002)
    parser.add_argument('--batch',type=int,default=1,help='maximum examples of equal length per batch')
    parser.add_argument('--model-seeds',default='{}',help='JSON mapping variant name to training seed')
    parser.add_argument('--split',choices=('dev','test'),default='dev')
    parser.add_argument('--sql-extra',action='store_true',help='secondary SQL evaluation only')
    args = parser.parse_args()
    if args.limit and args.split != 'dev':
        parser.error('limit is for dev only')
    if not args.output.resolve().is_relative_to(Path(r'E:\MosaicXX').resolve()) or args.output.exists():
        parser.error('use a new output path under MosaicXX')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    evaluate(args)
