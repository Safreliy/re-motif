"""Run the installed HF text forward with lazy decoder materialization, checking every step."""
import hashlib,json,os,sys
from pathlib import Path
import torch
from torch import nn
from tokenizers import Tokenizer
from mosaic19.model19.teacher import Teacher,hf
from mosaic19.model19.metrics import score

class LazyLayer(nn.Module):
    def __init__(self,t,index,trial):
        super().__init__()
        self.t,self.index,self.trial=t,index,trial

    def forward(self,x,**kwargs):
        layer=self.t.layer(self.index)
        ref=layer(x,**kwargs)
        candidate=self.t.step(layer,self.trial['h'],self.trial['ids'])
        self.trial['h']=candidate
        delta=(ref.float()-candidate.float()).abs()
        self.trial['errors'].append(delta.max().item())
        print(self.index,self.trial['errors'][-1],flush=True)
        return ref

@torch.inference_mode()
def main(depth):
    assert 1<=depth<=40
    t=Teacher()
    with torch.device('meta'):
        m=hf.Qwen4MoeTextModel(t.config)
    trial={}
    m.layers=nn.ModuleList(LazyLayer(t,i,trial) for i in range(depth))
    m.rotary_emb=t.rotary
    m.hyper_connection_mixer=t.mixer()
    head=t.head()
    tok=Tokenizer.from_file('model/tokenizer.json')
    tok.no_padding()
    tok.no_truncation()
    rows=[]
    for source in ['data','prose/data']:
        doc=json.loads(Path(source,'dev.jsonl').read_text('utf8').splitlines()[0])
        assert doc['split']=='dev'
        ids=torch.tensor([tok.encode(doc['text'],add_special_tokens=False).ids[:256]],device='cuda')
        trial.update(h=t.embed(ids),ids=ids,errors=[])
        if not rows:
            m.embed_tokens=nn.Embedding.from_pretrained(t.embedding.cuda(),freeze=True)
            m.eval()
        ref=m(input_ids=ids,use_cache=False).last_hidden_state
        candidate=m.hyper_connection_mixer(trial['h'])
        metrics=score(head,{'teacher':ref,'stream':candidate},ids)
        assert len(trial['errors'])==depth
        rows.append(dict(doc=doc['id'],token_sha_i32=hashlib.sha256(ids.int().cpu().numpy().tobytes()).hexdigest(),
                         max_abs=trial['errors'],equal=torch.equal(ref,candidate),metrics=metrics))
        summary=dict(pid=os.getpid(),depth=depth,docs=rows,peak=torch.cuda.max_memory_allocated(),
                     reserved=torch.cuda.max_memory_reserved())
        p=Path(f'summaries/ops_replay{depth}.json')
        p.with_suffix('.tmp').write_text(json.dumps(summary,allow_nan=False))
        p.with_suffix('.tmp').replace(p)
    assert all(row['equal'] and not any(row['max_abs']) for row in rows)

if __name__=='__main__': main(int(sys.argv[1]))
