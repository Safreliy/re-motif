"""Cross-check streaming against Transformers forward on identical checkpoint tensors."""
from pathlib import Path
import os,json,hashlib,sys
import torch
from torch import nn
from tokenizers import Tokenizer
from mosaic19.model19.teacher import Teacher,hf
from mosaic19.model19.metrics import score

@torch.inference_mode()
def check(depth):
    assert depth in [1,4]
    t=Teacher()
    tok=Tokenizer.from_file('model/tokenizer.json')
    tok.no_padding()
    tok.no_truncation()
    with torch.device('meta'):
        m=hf.Qwen4MoeTextModel(t.config)
    m.rotary_emb=t.rotary
    m.layers=nn.ModuleList([t.layer(i) for i in range(depth)])
    m.hyper_connection_mixer=t.mixer()
    head=t.head()
    docs=[]
    for source in ['data','prose/data']:
        text=json.loads(Path(source,'dev.jsonl').read_text('utf8').splitlines()[0])
        assert text['split']=='dev'
        seq=tok.encode(text['text'],add_special_tokens=False).ids[:256]
        ids=torch.tensor([seq],device='cuda')
        h=t.embed(ids)
        if not docs:
            m.embed_tokens=nn.Embedding.from_pretrained(t.embedding.cuda(),freeze=True)
            m.eval()
        states=[]
        hooks=[layer.register_forward_hook(lambda mod,a,y:states.append(y.detach().clone())) for layer in m.layers]
        baseline=m(input_ids=ids,use_cache=False).last_hidden_state
        for hook in hooks: hook.remove()
        assert len(states)==depth
        errs=[]
        for layer,target in zip(m.layers,states):
            h=t.step(layer,h,ids)
            errs.append(dict(equal=torch.equal(h,target),max_abs=(h.float()-target.float()).abs().max().item()))
        final=m.hyper_connection_mixer(h)
        # Check score plumbing only. Incomplete prefixes cannot measure network PPL.
        hidden={'teacher':baseline,'stream':final}
        scores=score(head,hidden,ids)
        docs.append(dict(doc=text['id'],tokens=len(seq),token_sha_i32=hashlib.sha256(ids.int().cpu().numpy().tobytes()).hexdigest(),
                         layers=errs,mixer_equal=torch.equal(final,baseline),head_shape=list(head.weight.shape),
                         targets=scores['teacher']['targets'],kl_sum=scores['stream']['kl_sum'],
                         nll_delta=scores['stream']['nll']-scores['teacher']['nll']))
    log=dict(pid=os.getpid(),depth=depth,docs=docs,peak=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved())
    print(log)
    Path(f'summaries/ops_official_{depth}.json').write_text(json.dumps(log))
    assert all(d['mixer_equal'] and d['kl_sum']==d['nll_delta']==0 and all(e['equal'] for e in d['layers']) for d in docs)
if __name__=='__main__': check(int(sys.argv[1]))
