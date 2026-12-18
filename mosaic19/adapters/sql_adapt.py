"""Train only final routed adapters through frozen Qwen4 hyper-connection and mixer."""
import json
import os
from pathlib import Path
import torch
import torch.nn.functional as F

from .core import Adapter,cache
from .pilot import tick,peaks,sha
from .sql import build,summarize,sha as hash_text

SPLITS = ('train','calibration','dev')
DEVICE = torch.device('cuda')
BANK = Path('runs/bank/L39_K176_S2_R0_all_q4x131.pt')


def prepare():
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file('model/tokenizer.json')
    tok.no_padding()
    tok.no_truncation()
    files = json.loads(Path('summaries/spider.json').read_bytes())['files']
    tasks,metadata = {},{}
    seen = set()
    for split in SPLITS:
        src = Path(f'data/spider/{split}.jsonl')
        assert sha(src)==files[split]['sha256']
        rows = list(map(json.loads,src.read_text('utf-8-sig').splitlines()))
        assert all(r['db_id'] in files[split]['dbs'] for r in rows)
        qs = build(rows,lambda s:tok.encode(s,add_special_tokens=False).ids,split)
        questions = {r['id']:hash_text(' '.join(r['question'].lower().split())) for r in rows}
        keys = set(files[split]['dbs'])
        for q in qs:
            keys.update([q['id'],questions[q['id']],q['token_sha256'],q['prompt_sha256']])
            assert q['choices']==[357,417,351,414]
        assert not keys.intersection(seen)
        seen.update(keys)
        tasks[split]=qs
        metadata[split]=dict(source=sha(src),tasks=[dict(length=len(q['ids']),
            **{k:v for k,v in q.items() if k!='ids'}) for q in qs])
    manifest = json.loads(Path('summaries/sql_dev.json').read_bytes())
    assert metadata['dev']['tasks']==manifest['tasks'] and sha('model/tokenizer.json')==manifest['tokenizer']
    return tasks,metadata


def inject(routed,shared,residual,weight):
    return residual+((routed+shared).unsqueeze(-2)*weight.unsqueeze(-1)).flatten(-2)


@torch.no_grad()
def extract(tasks):
    from mosaic19.model19.teacher import Teacher
    from mosaic19.bank import Bank
    teacher = Teacher()
    assert teacher.config.num_hidden_layers==40
    all_tasks = [q for split in SPLITS for q in tasks[split]]
    ids = [torch.tensor(q['ids'])[None,:] for q in all_tasks]
    h = [teacher.embed(tokens).cpu() for tokens in ids]
    for i in range(39):
        layer = teacher.layer(i)
        for j,tokens in enumerate(ids):
            h[j] = teacher.step(layer,h[j].cuda(),tokens).cpu()
        del layer
        print('prefix',i,flush=True)
    layer = teacher.layer(39)
    mixer = teacher.mixer().requires_grad_(False)
    head = teacher.head().requires_grad_(False)
    choices = all_tasks[0]['choices']
    readout = head.weight[choices].float()
    rows = []
    slots = {}
    def hyper(mod,args,out):
        slots['residual'],slots['weight'] = [v[0,-1].clone() for v in out[1:]]
    def routed(mod,args,out):
        slots['x'],slots['r'],slots['p'] = [v[-1].clone() for v in args]
        slots['teacher'] = out[-1].clone()
    def save(key):
        def record(mod,args,out):
            slots[key] = out[-1].clone()
        return record
    hooks = [layer.mlp_hyper_connection.register_forward_hook(hyper),
             layer.mlp.experts.register_forward_hook(routed),
             layer.mlp.shared_expert.register_forward_hook(save('shared')),
             layer.mlp.shared_expert_gate.register_forward_hook(save('gate'))]
    for j,tokens in enumerate(ids):
        slots.clear()
        hidden = teacher.step(layer,h[j].cuda(),tokens)
        slots['shared'] = slots['gate'].sigmoid()*slots['shared']
        check = inject(*(slots[k] for k in ('teacher','shared','residual','weight')))
        torch.testing.assert_close(check,hidden[0,-1],rtol=0,atol=0)
        slots['native'] = head(mixer(hidden)[:,-1])[0,choices].float()
        rows.append(dict(slots))
    for hook in hooks:
        hook.remove()
    del layer,head,h,teacher
    bank_module = Bank(BANK)
    bank = dict(bank_module.named_buffers())
    bank['ids'] = bank['ids'].long()
    data = {}
    start = 0
    for split in SPLITS:
        stop = start+len(tasks[split])
        pack = {k:torch.stack([r[k] for r in rows[start:stop]]) for k in rows[0]}
        pack['labels'] = torch.tensor([q['gold'] for q in tasks[split]],device=DEVICE)
        pack['y'],pack['mid'] = cache(bank,pack['x'],pack['r'])
        pack['ref'] = bank_module(pack['x'],pack['r'],pack['p'])
        data[split] = pack
        start = stop
    return data,bank,mixer,readout


def route(model,d):
    pred = model(d['x'],d['r'],d['y'],d['mid'])
    return (pred*d['p'].float()[...,None]).sum(1).to(d['x'].dtype)


def logits(out,d,mixer,readout):
    h = inject(out,d['shared'],d['residual'],d['weight'])
    return F.linear(mixer(h[:,None])[:,0].float(),readout)


def train(bank,data,mixer,readout,mode):
    device = readout.device
    if device.type=='cuda':
        torch.cuda.reset_peak_memory_stats()
    start = tick(device)
    torch.manual_seed(1901)
    model = Adapter(bank,mode,26112)
    groups = [dict(params=[model.c],lr=.01)]
    if model.rank:
        groups.append(dict(params=[model.a,model.b],lr=.001))
    opt = torch.optim.Adam(groups,foreach=False)
    def loss(split):
        d = data[split]
        return F.cross_entropy(logits(route(model,d),d,mixer,readout),d['labels'])
    history = []
    best = float('inf')
    for step in range(17):
        l = loss('train')
        if step in (0,1,2,4,8,16):
            with torch.no_grad():
                val = loss('calibration').item()
                history.append(dict(step=step,train=l.item(),calibration=val))
                if val<best:
                    best = val
                    selected = step
                    snapshot = {k:v.clone() for k,v in model.state_dict().items()}
        if step<16:
            opt.zero_grad(set_to_none=True)
            l.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
    model.load_state_dict(snapshot)
    params = sum(p.numel() for p in model.parameters())
    return model,dict(history=history,selected=selected,trainable=params,extra_bytes=4*params,
                      selected_calibration=best,fit_s=tick(device)-start,**peaks(device))


def main():
    tasks,metadata = prepare()
    assert sha(BANK)=='0426b9c5b0552ad8095fb5a27b1a1c4dced6592ede4d9b97442cbe1e739af080'
    result = dict(pid=os.getpid(),bank_sha=sha(BANK),bank_bytes=BANK.stat().st_size,
                  splits=metadata,seed=1901,torch=torch.__version__,script=sha(__file__))
    print('tasks',[(k,len(v)) for k,v in tasks.items()],flush=True)
    start = tick(DEVICE)
    data,bank,mixer,readout = extract(tasks)
    result.update(extract_s=tick(DEVICE)-start,extract_peak=peaks(DEVICE))
    models = {'fixed':Adapter(bank,'fixed',0)}
    fits = {}
    for mode in ('static','dynamic','lora'):
        models[mode],fits[mode] = train(bank,data,mixer,readout,mode)
        print(mode,fits[mode]['selected'],flush=True)
    result['fits'] = fits
    result['best'] = min(fits,key=lambda k:fits[k]['selected_calibration'])
    with torch.no_grad():
        outputs = {}
        for split,d in data.items():
            scores = {'native':d['native'],'teacher':logits(d['teacher'],d,mixer,readout),
                      'reference':logits(d['ref'],d,mixer,readout)}
            for k,model in models.items():
                scores[k] = logits(route(model,d),d,mixer,readout)
            outputs[split] = dict(native_replay_max=float((scores['native']-scores['teacher']).abs().max()),
                bank_replay_max=float((scores['reference']-scores['fixed']).abs().max()),
                scores={k:summarize(tasks[split],s.tolist()) for k,s in scores.items()})
            print(split,[(k,v['correct'],v['nll']) for k,v in outputs[split]['scores'].items()],flush=True)
        result['outputs'] = outputs
    with Path('summaries/Dsql.json').open('x',encoding='utf8') as f:
        json.dump(result,f,allow_nan=False)


if __name__=='__main__':
    main()
