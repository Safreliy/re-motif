"""Secondary deterministic D comparison. Test only after audit freeze. Dry run on dev via --dev-check."""
import argparse
import hashlib
import json
import time
from pathlib import Path
from unittest.mock import patch

PLANS = {
    'd6_uniform': ('4d3a324008b3a82afc1cebe9c43059f6ca8c00e7245a436d202d4bcd2a077f53',14215832856),
    'd6_protect': ('d417d27bf086a48e384d6bb2aa339b062bed1c42ca797832f31fc595ca3ec706',14215570644),
}
DENSE = {
    'd6_uniform': 'a2918d697814fff72dcd7049bc853cafd2c5bf6a239c8e27986401c674112c85',
    'd6_protect': '46f16de3dd3dd8e0cc002feee53e9dfa98c411b3a459de8eb6520888b9c95156',
}
HOT = '211bd227dec06d597a26a1f2842b8111b0c416a95c0888553c9fcebfa8625cb4'


def check_plan(model, plan, loaded, train):
    sha, size = PLANS[model]
    if not (plan['dp_sha']==sha and plan['hot_sha']==HOT and plan['train_sha']==train
            and hashlib.sha256(bytes(plan['dense'])).hexdigest()==DENSE[model]
            and plan['exact_rows']==65536 and loaded['ple_cpu_mmap']==0
            and loaded['cuda_weights']==loaded['weight_storage']==size):
        raise ValueError('Unexpected D assembly')


def preflight(paths, manifest, tok, examples):
    for key,path in paths.items():
        if hashlib.sha256(path.read_bytes()).hexdigest()!=manifest[key]['sha256']:
            raise ValueError(key)
    datasets = {}
    for key,path in paths.items():
        rows = list(examples(path,tok,'test',None))
        if len(rows)!=manifest[key]['n'] or len({d['group'] for d,_ in rows})!=len(rows):
            raise ValueError('source groups')
        if key=='test':
            if {d['id'] for d,_ in rows}!=set(range(200066,200138)):
                raise ValueError('source IDs')
            if any(ids.numel()!=256 for _,ids in rows):
                raise ValueError('short input')
        datasets[key] = rows
    return datasets


DEV_TASKS = 'c7011988d37b2540a8f770de04d345aad5b1f9348ceebdf47773898a1b695cce'


def dev_tasks(path,tok,examples):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=DEV_TASKS:
        raise ValueError('tasks_dev SHA')
    rows = list(examples(path,tok,'dev',4))
    if (len(rows)!=12 or any(sum(d['domain']==domain for d,_ in rows)!=4
                             for domain in ('python','sql','prose'))):
        raise ValueError('dev task coverage')
    return rows


def trace(m,head,seen):
    def inputs(mod,args,kwargs):
        ids = kwargs['input_ids']
        seen.setdefault('calls',[]).append(dict(use_cache=kwargs['use_cache'],
            shape=list(ids.shape),token_sha256=hashlib.sha256(ids.cpu().int().numpy().tobytes()).hexdigest()))
    def mixer(mod,args,kwargs,out):
        seen.setdefault('mix',[]).append(list(out.shape))
    def last(mod,args):
        seen.setdefault('last',[]).append(list(args[0].shape))
    return [m.register_forward_pre_hook(inputs,with_kwargs=True),
            m.hyper_connection_mixer.register_forward_hook(mixer,with_kwargs=True),
            head.register_forward_pre_hook(last)]


def verify_trace(seen,row,width):
    expected = dict(calls=[dict(use_cache=False,shape=[1,row['input_tokens']],
        token_sha256=row['token_sha256'])],mix=[[1,row['input_tokens'],width]],last=[[1,width]])
    if seen!=expected:
        raise ValueError(f'Unexpected forward {seen}')


def evaluate(model, data, tag,dev=False):
    import torch
    from tokenizers import Tokenizer
    from mosaic20.teacher.evaluate import examples
    from . import bench
    manifest = json.loads(Path('mosaic20/audit/manifest.json' if dev else 'mosaic20/audit/reserve.json').read_bytes())['files']
    files = ['tasks_dev'] if dev else ['test','tasks_test']
    paths = {k:data/(k+'.jsonl') for k in files}
    out = Path('summaries')/tag
    for name in ['meta',*files]:
        if out.with_suffix('.'+name+'.jsonl').exists():
            raise FileExistsError(tag)
    torch.manual_seed(19)
    a = argparse.Namespace(root=Path('E:/MosaicXIX'),scheme='uniform',quota=96,
        dp=Path('summaries/dp6_251666432.json'),hybrid=[],cpu=False,hot3=False,
        mixed_hot=True,hot=65536,protect='dense' if model=='d6_protect' else None)
    tok = Tokenizer.from_file(str(a.root/'model/tokenizer.json'))
    tok.no_padding()
    tok.no_truncation()
    letters = [tok.encode(c,add_special_tokens=False).ids for c in 'ABCD']
    if any(len(ids)!=1 for ids in letters):
        raise ValueError('letters')
    datasets = ({'tasks_dev':dev_tasks(paths['tasks_dev'],tok,examples)} if dev
                else preflight(paths,manifest,tok,examples))
    start = time.monotonic()
    events = {}
    def emit(event,**values):
        events[event] = values
        print(json.dumps(dict(event=event,elapsed=time.monotonic()-start,**values),allow_nan=False),file=log,flush=True)
        print(event,flush=True)
    with torch.inference_mode(),out.with_suffix('.meta.jsonl').open('x') as log:
        emit('start',model=model,args={k:str(v) for k,v in vars(a).items()},seed=19)
        emit('inputs',files={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in paths.items()},
             letters=[t[0] for t in letters],runner_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             tokenizer_sha=hashlib.sha256((a.root/'model/tokenizer.json').read_bytes()).hexdigest())
        t0 = bench.now()
        m,head = bench.assemble(a,emit)
        emit('assembly',duration=bench.now()-t0)
        seen = {}
        handles = trace(m,head,seen) if dev else []
        check_plan(model,events['plan'],events['loaded'],manifest['train']['sha256'])
        with patch.object(bench.hf,'eager_attention_forward',bench.head_sliced):
            for key,rows in datasets.items():
                stage = bench.now()
                target = out.with_suffix('.'+key+'.jsonl')
                with target.open('x') as f:
                    for i,(doc,ids) in enumerate(rows):
                        row = {k:doc[k] for k in ('id','domain','group','split')}
                        row.update(model=model,seed=None,input_tokens=ids.numel(),
                            token_sha256=hashlib.sha256(ids.int().numpy().tobytes()).hexdigest())
                        seen.clear()
                        ids = ids.cuda()
                        if dev:
                            t0 = bench.now()
                        h = m(input_ids=ids,use_cache=False).last_hidden_state
                        if key=='test':
                            values = bench.score(head,h[0,:-1],ids)
                            row.update(targets=255,nll_sum=values['nll'],nll=values['nll']/255)
                        else:
                            logits = head(h[:,-1])[0,[t[0] for t in letters]].float()
                            if dev:
                                elapsed = bench.now()-t0
                                verify_trace(seen,row,h.shape[-1])
                                emit('trace',id=row['id'],duration=elapsed,**seen)
                            pred = int(logits.argmax())
                            row.update(logits=logits.tolist(),pred=pred,correct=int(pred==doc['answer']))
                        print(json.dumps(row,allow_nan=False),file=f)
                        del h
                        if (i+1)%24==0:
                            print(key,i+1,flush=True)
                emit('complete',key=key,duration=bench.now()-stage,sha256=hashlib.sha256(target.read_bytes()).hexdigest())


        for handle in handles:
            handle.remove()


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('model',choices=PLANS)
    p.add_argument('data',type=Path)
    p.add_argument('tag')
    gate = p.add_mutually_exclusive_group(required=True)
    gate.add_argument('--audit-frozen',action='store_true')
    gate.add_argument('--dev-check',action='store_true')
    args = p.parse_args()
    if not args.tag.isidentifier():
        p.error('invalid tag')
    evaluate(args.model,args.data,args.tag,args.dev_check)
