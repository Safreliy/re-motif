"""One protected CUDA model per process. Only enter test after the common audit lock."""
import argparse
import json
import re
import sys
import time
from pathlib import Path
from unittest.mock import patch

from . import heldout, jointdev as j

DP = Path('mosaic20/d/dp6_protected.json')
DATA = Path('data')
ROOT = Path('E:/MosaicXIX')


def validate(recipe):
    if not recipe['model'].isidentifier() or len(recipe['layers']) != 40:
        raise ValueError('model or depth')
    seeds = []
    for i, layer in enumerate(recipe['layers']):
        match = re.fullmatch(r'runs/a_[A-Za-z0-9_]+_(200[123])_L%02d\.pt' % i, layer['path'])
        if not match or any(not re.fullmatch('[a-f0-9]{64}', layer[k]) for k in ('sha256','bits_sha')):
            raise ValueError(f'layer {i}')
        seeds.append(int(match[1]))
    prefix = recipe['prefix_layers']
    train = recipe['train_layers']
    replaced = recipe.get('replaced_layers',list(range(len(prefix),40)))
    if (prefix!=list(range(len(prefix))) or len(prefix)>40 or
            sorted(set(replaced))!=replaced or not set(replaced)<=set(range(len(prefix),40)) or
            sorted(set(train))!=train or not set(train)<=set(replaced) or
            recipe['train_seed']!=recipe['seed'] or
            any(seed!=(recipe['prefix_seed'] if i in prefix else
                       recipe['seed'] if i in replaced else recipe['init_seed'])
                for i,seed in enumerate(seeds))):
        raise ValueError('prefix or tail seed')
    if not recipe['dev_only']:
        if (recipe['prefix_seed']!=recipe['seed'] or recipe['init_seed']!=recipe['seed']
                or recipe['train_sha']!=j.TRAIN or recipe['dev_sha']!=j.DEV):
            raise ValueError('full independent seeds required')
    if type(recipe['seed']) is not int or recipe['seed'] not in (2001,2002,2003):
        raise ValueError('checkpoint seed')
    return [f"{i}={r['path']}" for i,r in enumerate(recipe['layers'])]


def check_banks(recipe, banks, depth):
    if not 1<=depth<=40 or len(banks)!=depth:
        raise ValueError('depth')
    for i,(wanted,actual) in enumerate(zip(recipe['layers'][:depth],banks,strict=True)):
        if (actual['i']!=i or actual['correction']!='bank' or actual['correction_bytes']!=389360
                or any(actual[k]!=wanted[k] for k in ('sha256','bits_sha','payload'))
                or ('bits' in wanted and wanted['bits']!=actual['bits'])
                or j.sha(bytes(actual['bits']))!=wanted['bits_sha']):
            raise ValueError(f'bank {i}')


def check(recipe, banks, plan, loaded):
    check_banks(recipe,banks,40)
    if (loaded['routed']!=9906634338 or loaded['ple_cpu_mmap']!=0 or
            loaded['weight_storage']!=14215416404 or loaded['cuda_weights']!=14215416404 or
            plan['dense']!=j.DENSE or plan['train_sha']!=j.TRAIN or plan['hot_sha']!=j.HOT or
            plan['exact_rows']!=65536 or plan['dp_sha']!=j.PROTECTED):
        raise ValueError('protected assembly')


def datasets(dev, tok, examples, ppl_only):
    if dev:
        j.checked(DATA/'dev.jsonl',j.DEV)
        docs = list(examples(DATA/'dev.jsonl',tok,'dev',None))
        if (sorted(d['id'] for d,_ in docs)!=list(range(200048,200066))
                or any(ids.numel()!=256 for _,ids in docs)):
            raise ValueError('dev documents')
        result = {'dev':docs}
        if not ppl_only:
            result['tasks_dev'] = heldout.dev_tasks(DATA/'tasks_dev.jsonl',tok,examples)
        return result
    manifest = json.loads(Path('mosaic20/audit/reserve.json').read_bytes())['files']
    keys = ['test'] if ppl_only else ['test','tasks_test']
    return heldout.preflight({k:DATA/(k+'.jsonl') for k in keys},manifest,tok,examples)


def score(bench, m, head, data, recipe, out, emit, dev):
    seen = {}
    with patch.object(bench.hf,'eager_attention_forward',bench.head_sliced):
        for key,rows in data.items():
            task = key.startswith('tasks_')
            target = out.with_suffix('.'+key+'.jsonl')
            hooks = heldout.trace(m,head,seen) if task and dev else []
            start = bench.now()
            with target.open('x') as f:
                for doc,ids in rows:
                    row = {k:doc[k] for k in ('id','domain','group','split')}
                    row.update(model=recipe['model'],seed=recipe['seed'],input_tokens=ids.numel(),
                               token_sha256=j.sha(ids.int().numpy().tobytes()))
                    seen.clear()
                    ids = ids.cuda()
                    if hooks:
                        t = bench.now()
                    h = m(input_ids=ids,use_cache=False).last_hidden_state
                    if task:
                        logits = head(h[:,-1])[0,[32,33,34,35]].float()
                        if hooks:
                            elapsed = bench.now()-t
                            heldout.verify_trace(seen,row,2048)
                            emit('trace',id=row['id'],duration=elapsed,**seen)
                        pred = int(logits.argmax())
                        row.update(logits=logits.tolist(),pred=pred,correct=int(pred==doc['answer']))
                    else:
                        loss = bench.score(head,h[0,:-1],ids)['nll']
                        row.update(targets=255,nll_sum=loss,nll=loss/255)
                    del h
                    print(json.dumps(row,allow_nan=False),file=f,flush=True)
            for hook in hooks:
                hook.remove()
            emit('complete',key=key,duration=bench.now()-start,sha256=j.sha(target.read_bytes()))


def assemble(recipe,emit,*,original=None,recipe_sha=None):
    from . import bench
    if original is None:
        original = bench.assemble
    specs = validate(recipe)
    j.checked(DP,j.PROTECTED)
    a = argparse.Namespace(root=ROOT,scheme='uniform',quota=96,dp=DP,hybrid=specs,cpu=False,
                           hot3=False,mixed_hot=True,hot=65536,protect=None)
    banks, events = [], {}
    def observe(event,**values):
        if event=='hybrid':
            banks.append(values)
        events[event] = values
        emit(event,**values)
    start = bench.now()
    with patch.object(bench,'choose',return_value=dict(dense=j.DENSE,selected=None)):
        model = original(a,observe)
    check(recipe,banks,events['plan'],events['loaded'])
    emit('assembly',duration=bench.now()-start,model=recipe['model'],bank_seed=recipe['seed'],
         prefix_seed=recipe['prefix_seed'],init_seed=recipe['init_seed'],
         train_seed=recipe['train_seed'],prefix_kind=recipe['prefix_kind'],
         prefix_layers=recipe['prefix_layers'],train_layers=recipe['train_layers'],
         replaced_layers=recipe.get('replaced_layers',list(range(len(recipe['prefix_layers']),40))),
         recipe_sha=recipe_sha,runner_sha=j.sha(Path(__file__).read_bytes()))
    return model

def run(args):
    import torch
    from tokenizers import Tokenizer
    from mosaic20.teacher.evaluate import examples
    from . import bench
    recipe = json.loads(j.checked(args.recipe,args.sha))
    specs = validate(recipe)
    if args.audit_frozen and recipe['dev_only']:
        raise ValueError('dev recipe')
    j.checked(DP,j.PROTECTED)
    out = Path('summaries')/args.tag
    if list(out.parent.glob(args.tag+'.*.jsonl')) or out.with_suffix('.jsonl').exists():
        raise FileExistsError(out)
    if args.generate:
        argv = ['bench','--tag',args.tag,'--scheme','uniform','--mixed-hot','--hot','65536',
                '--dp',str(DP),'--docs','0','--decode','256','--hybrid',*specs]
        original = bench.assemble
        def generate_model(a,emit):
            return assemble(recipe,emit,original=original,recipe_sha=args.sha)
        with patch.object(bench,'assemble',generate_model), patch.object(sys,'argv',argv):
            return bench.main()

    torch.manual_seed(19)
    tokpath = ROOT/'model/tokenizer.json'
    tok = Tokenizer.from_file(str(tokpath))
    tok.no_padding()
    tok.no_truncation()
    if [tok.encode(c,add_special_tokens=False).ids for c in 'ABCD']!=[[32],[33],[34],[35]]:
        raise ValueError('letters')
    data = datasets(args.dev_check,tok,examples,args.ppl_only)
    start = time.monotonic()
    def emit(event,**values):
        print(json.dumps(dict(event=event,elapsed=time.monotonic()-start,**values),
                         default=str,allow_nan=False),file=log,flush=True)
        print(event,flush=True)
    with torch.inference_mode(),out.with_suffix('.meta.jsonl').open('x') as log:
        emit('start',model=recipe['model'],bank_seed=recipe['seed'],args=vars(args),hybrid=specs,seed=19)
        emit('inputs',files={k:j.sha((DATA/(k+'.jsonl')).read_bytes()) for k in data},
             letters=[32,33,34,35],runner_sha=j.sha(Path(__file__).read_bytes()),
             tokenizer_sha=j.sha(tokpath.read_bytes()))
        m,head = assemble(recipe,emit,recipe_sha=args.sha)
        score(bench,m,head,data,recipe,out,emit,args.dev_check)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--recipe',required=True,type=Path)
    p.add_argument('--sha',required=True)
    p.add_argument('--tag',required=True)
    p.add_argument('--ppl-only',action='store_true')
    gate = p.add_mutually_exclusive_group(required=True)
    for mode in ('dev-check','audit-frozen','generate'):
        gate.add_argument('--'+mode,action='store_true')
    args = p.parse_args()
    if not args.tag.isidentifier() or (args.generate and args.ppl_only):
        p.error('invalid tag or mode')
    run(args)
