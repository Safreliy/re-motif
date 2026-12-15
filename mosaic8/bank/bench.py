"""Full-model fixed-index screen and fresh-process replay, series B."""
import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .packed import pack, save, load, sha, storage
from .select import capture, activation_order, reorder, select, statistics, prune


def dump(path, obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False), encoding='utf8')
    tmp.replace(path)


def read(path):
    with path.open(encoding='utf8') as f:
        return [json.loads(line) for line in f]


def base(args):
    from transformers import AutoModel, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    model = AutoModel.from_pretrained(args.model,local_files_only=True,weights_only=True,
        dtype=torch.float16,attn_implementation='sdpa').cuda().eval().requires_grad_(False)
    return model,tokenizer


def tokenize(tok,texts,length=96):
    return tok(texts,truncation=True,max_length=length,padding=True,return_tensors="pt").to("cuda")


def encode(model, batch):
    return F.normalize(model(**batch).last_hidden_state[:,0].float(), dim=1)


def datasets(args, tok):
    for domain in args.domains:
        data,cache = args.data/domain,args.cache/domain
        queries = read(data/f'{args.split}.jsonl')
        docs = read(data/'docs.jsonl')
        D = np.load(cache/'docs.npy')
        assert len(docs)==len(D)
        order = sorted(range(len(queries)),key=lambda k:len(queries[k]['text']))
        batches = [tokenize(tok,[queries[k]['text'] for k in order[i:i+args.bs]])
                   for i in range(0,len(order),args.bs)]
        yield domain,(docs,queries,D,batches,np.argsort(order))


@torch.no_grad()
def evaluate(model, data, out, name):
    from mosaic8.search.evaluate import evaluate as search
    metrics = {}
    out.mkdir(parents=True, exist_ok=True)
    for domain,(docs,queries,D,batches,idx) in data.items():
        Q = torch.cat([encode(model,b) for b in batches]).cpu().numpy()[idx]
        path = out/f'{name}.{domain}.jsonl'
        res = search(docs, queries, D, Q, out=path)
        metrics[domain] = {k:float(res[k]) for k in ['ndcg10','recall50']}
        metrics[domain].update(n=len(Q),rank_sha256=sha(path))
        print(name,domain,metrics[domain],flush=True)
    return metrics


def key(metrics, size):
    return (np.mean([r['ndcg10'] for r in metrics.values()]),
            np.mean([r['recall50'] for r in metrics.values()]),-size)


def train_rows(args):
    generator = random.Random(args.seed)
    rows = []
    for domain in args.domains:
        train = read(args.data/domain/'train.jsonl')
        rows.extend(generator.sample(train,min(args.fit,len(train))))
    generator.shuffle(rows)
    return rows


def screen(args):
    start = time.perf_counter()
    model,tok = base(args)
    data = dict(datasets(args,tok))
    results = {}
    root = args.out
    rows = train_rows(args)
    batch = tokenize(tok,[r['text'] for r in rows])
    samples = capture(model,batch,args.tokens,args.seed)
    dump(root/'fit.json',dict(ids=[r['id'] for r in rows], seed=args.seed,width=args.width,
                              tokens=args.tokens,domains=args.domains))
    results['base'] = dict(metrics=evaluate(model,data,root/'ranks','base'))
    for grouping in args.grouping:
        if grouping == 'activity':
            order = activation_order(model,samples)
            reorder(model,order)
            np.save(root/'order.npy',order.cpu().short().numpy())
        ts = time.perf_counter()
        stats = statistics(model,samples,args.width)
        print(grouping,'stats sec',time.perf_counter()-ts,flush=True)
        torch.save(stats,root/f'stats_{grouping}.pt')
        for rate in args.rates:
            for method in args.methods:
                variant = f'{grouping}_{method}_{rate}'
                begin = time.perf_counter()
                mapping = select(stats,rate,method,args.seed)
                mapping.update(width=args.width, grouping=grouping)
                dump(root/'maps'/f'{variant}.json',mapping)
                # Clone modules but share immutable base parameters until replaced.
                m = copy.deepcopy(model,{id(p):p for p in model.parameters()})
                if method=='prune':
                    prune(m,mapping['routes'])
                    accounting = dict(packed=sum(p.nbytes for p in m.state_dict().values()))
                else:
                    pack(m,mapping['routes'])
                    accounting = storage(m)
                metrics = evaluate(m,data,root/'ranks',variant)
                del m
                results[variant] = dict(metrics=metrics,storage=accounting,
                                        seconds=time.perf_counter()-begin,elapsed=time.perf_counter()-start)
                dump(root/'screen.json',results)
    candidates = [name for name in results if name!='base' and '_prune_' not in name]
    ranked = sorted(candidates,key=lambda n:key(results[n]['metrics'],results[n]['storage']['packed']),reverse=True)
    dump(root/'selected.json',ranked)
    print('dev sorted',ranked,'seconds',time.perf_counter()-start,flush=True)


def load_map(root, name):
    return json.loads((root/'maps'/f'{name}.json').read_text(encoding='utf8'))


def ordered(model, root, mapping):
    if mapping['grouping'] in ('activity','rank'):
        reorder(model,np.load(root/'order.npy'))
    return model


def assemble(model, root, source, name):
    """Consume a dense base; optionally restore changed donor parameters."""
    mapping = load_map(source,name)
    ordered(model,source if mapping['grouping']=='rank' else root,mapping)
    pack(model,mapping['routes'],None if mapping['mode'] in ('cap','rank') else mapping.get('gains'))
    if 'update' in mapping:
        update = mapping['update']
        path = source/update['file']
        if sha(path)!=update['sha256']:
            raise ValueError(f'bad donor update: {path}')
        state = torch.load(path,weights_only=True,map_location=model.bank.wo.device)
        model.bank.wo.index_copy_(0,state['indices'],state['wo'])
    return model


def deploy(args):
    root = args.out
    model,tok = base(args)
    source = root/args.source
    name = args.variant or json.loads((source/'selected.json').read_text())[0]
    assemble(model,root,source,name)
    root = root/args.bundle
    manifest = save(model,tok,root/'deploy')
    data = dict(datasets(args,tok))
    metrics = evaluate(model,data,root/'ranks','saved')
    dump(root/'save.json',dict(name=name,source=args.source,metrics=metrics,manifest=manifest))
    print(name,manifest['storage'],flush=True)


def replay(args):
    root = args.out/args.bundle
    model,tok = load(root/'deploy')
    data = dict(datasets(args,tok))
    metrics = evaluate(model,data,root/'ranks',f'reload_{args.split}')
    report = dict(metrics=metrics,storage=storage(model))
    if args.split=='dev':
        prev = json.loads((root/'save.json').read_text())
        report['identical'] = (metrics == prev['metrics'])
    dump(root/f'reload_{args.split}.json',report)
    if args.split=='dev' and not report['identical']:
        raise RuntimeError('reload differs; inspect ranks')


def parser(rate_type=int):
    p = argparse.ArgumentParser()
    p.add_argument('--model', default=r'D:\MosaicVIII\bge-m3')
    p.add_argument('--data', type=Path,default=Path('data'))
    p.add_argument('--cache',type=Path,default=Path('cache'))
    p.add_argument('--out',type=Path,default=Path('ab/b'))
    p.add_argument('--domains',nargs='+',default=['pg','fiqa'])
    p.add_argument('--bs',type=int,default=64)
    p.add_argument('--fit',type=int,default=64)
    p.add_argument('--tokens',type=int,default=96)
    p.add_argument('--seed',type=int,default=808)
    p.add_argument('--width',type=int,default=64)
    p.add_argument('--rates',type=rate_type,nargs='+',default=[5,10,20])
    p.add_argument('--methods',nargs='+',default='function random weight response intra inter forced prune'.split())
    p.add_argument('--grouping',nargs='+',choices=['contiguous','activity'],default=['contiguous','activity'])
    p.add_argument('--variant')
    p.add_argument('--source',default='.')
    p.add_argument('--bundle',default='.')
    p.add_argument('--split',choices=['dev','test'],default='dev')
    return p


def main():
    p = parser()
    p.add_argument('action',choices=['screen','deploy','replay'])
    args = p.parse_args()
    if args.split!='dev' and args.action!='replay':
        p.error('only replay may use test')
    if 'activity' in args.grouping[:-1]:
        p.error('activity grouping must be last')
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision('highest')
    globals()[args.action](args)


if __name__ == '__main__':
    main()
