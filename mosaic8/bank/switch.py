"""B3 pre-test selection. One physical frozen bank and three hard-address payloads."""
import json
from copy import copy

import numpy as np
import torch

from .bench import (assemble, base, datasets, dump, evaluate, load_map, parser)
from .packed import load, save, sha, storage

NAME = 'activity_response_5'
SEEDS = (808,809,810)


def encode_map(routes, fixed):
    """Translate global neuron-group IDs into compact slots, preserving all bank rows."""
    r = np.asarray(routes,dtype=np.int64)
    ref = np.asarray(fixed,dtype=np.int64)
    used = np.unique(ref)
    if (ref.shape != r.shape or r.ndim != 2 or r.size>32767 or
            not np.array_equal(used,np.unique(r))):
        raise ValueError('wrong bank or map shape')
    if not np.array_equal(ref.ravel()==np.arange(ref.size),r.ravel()==np.arange(r.size)):
        raise ValueError('private slots changed')
    return np.searchsorted(used,r).astype('<u2').tobytes()


@torch.no_grad()
def install(model, raw):
    """In-place switch. Only 24×64 signed INT16 indices change on the GPU."""
    b = model.bank
    idx = np.frombuffer(raw,dtype='<u2')
    if len(idx)!=b.addresses.numel() or not np.array_equal(np.unique(idx),np.arange(len(b.wi))):
        raise ValueError('invalid call map')
    b.addresses.copy_(torch.from_numpy(idx.astype(np.int16)).view_as(b.addresses))


def read_json(path):
    return json.loads(path.read_text(encoding='utf8'))


def evaluation_data(args,tok):
    source = copy(args)
    if args.split=='test':
        source.split = 'test.labeled'
    return dict(datasets(source,tok))


def prepare(args):
    root = args.out
    folder = root/args.bundle
    maps = folder/'maps'
    maps.mkdir(parents=True,exist_ok=True)
    model,tok = base(args)
    data = evaluation_data(args,tok)
    metrics = evaluate(model,data,folder/'dev','base')
    fixed = load_map(root,NAME)
    assemble(model,root,root,NAME)
    deployment = save(model,tok,folder/'deploy')
    manifest = dict(name=NAME,seeds=SEEDS,supervised=0,
                    objective='FiQA test mean nDCG@10 versus fixed, original document index',
                    bank_sha256=deployment['files']['bank.pt']['sha256'],storage=storage(model),
                    order_sha256=sha(root/'order.npy'),domains=args.domains,bs=args.bs,
                    indices={d:dict(docs=sha(args.data/d/'docs.jsonl'),index=sha(args.cache/d/'docs.npy'))
                             for d in args.domains},
                    dev_base=metrics,maps={})
    for label,src in [('fixed',root)]+[(str(s),root/f'discrete{s}_0') for s in SEEDS]:
        spec = load_map(src,NAME)
        payload = encode_map(spec['routes'],fixed['routes'])
        path = maps/(label+'.u16')
        path.write_bytes(payload)
        if label=='fixed':
            if payload!=model.bank.addresses.cpu().numpy().astype('<u2').tobytes():
                raise ValueError('compiled ordering differs')
        summary = read_json(src/('screen.json' if label=='fixed' else 'results.json'))[NAME]
        manifest['maps'][label] = dict(file=path.name,bytes=len(payload),sha256=sha(path),
            source=sha(src/'maps'/f'{NAME}.json'),dev=summary['metrics'],
            changed=int(np.sum(np.array(spec['routes'])!=np.array(fixed['routes']))))
    dump(folder/'selection.json',manifest)
    print('selection',sha(folder/'selection.json'),flush=True)


def replay(args):
    root = args.out/args.bundle
    lock = read_json(root/'selection.json')
    split = args.split
    if lock['domains']!=args.domains or args.bs!=lock['bs']:
        raise ValueError('batch size or domains differ')
    if lock['bank_sha256']!=sha(root/'deploy'/'bank.pt'):
        raise ValueError('unexpected bank')
    for domain,hashes in lock['indices'].items():
        if (sha(args.cache/domain/'docs.npy')!=hashes['index'] or
                sha(args.data/domain/'docs.jsonl')!=hashes['docs']):
            raise ValueError('retrieval corpus differs')
    model,tok = load(root/'deploy')
    data = evaluation_data(args,tok)
    out = root/split
    report = dict(selection=sha(root/'selection.json'),metrics={})
    for name in ('fixed',*map(str,SEEDS),'return'):
        label = 'fixed' if name=='return' else name
        record = lock['maps'][label]
        path = root/'maps'/record['file']
        if sha(path)!=record['sha256']:
            raise ValueError('map checksum differs')
        install(model,path.read_bytes())
        result = evaluate(model,data,out,name)
        report['metrics'][name] = result
        if split=='dev' and record['dev']!=result:
            dump(out/'mismatch.json',report)
            raise RuntimeError(f'{name} clean process differs from original dev run')
    report['return_identical'] = report['metrics']['return']==report['metrics']['fixed']
    dump(out/'replay.json',report)
    if not report['return_identical']:
        raise RuntimeError('return differs')
    print('replayed',report['selection'],split,flush=True)


def main():
    p = parser()
    p.set_defaults(bundle='switch')
    p.add_argument('action',choices=['prepare','replay','baseline'])
    args = p.parse_args()
    torch.manual_seed(808)
    torch.set_float32_matmul_precision('highest')
    if args.action=='prepare':
        if args.split!='dev':
            p.error('prepare is dev only')
        prepare(args)
    elif args.action=='baseline':
        model,tok = base(args)
        out = args.out/args.bundle/args.split
        dump(out/'baseline.json',evaluate(model,evaluation_data(args,tok),out,'base'))
    else:
        replay(args)


if __name__=='__main__':
    main()
