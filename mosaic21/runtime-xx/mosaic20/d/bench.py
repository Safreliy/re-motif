"""Batch-one generation with no CPU weight offload except explicit exact PLE."""
import argparse
import ctypes
import hashlib
import json
import os
import time
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from tokenizers import Tokenizer

from mosaic19.inference.attention import head_sliced
from mosaic19.inference.packed import Experts, Packed
from mosaic19.inference.scoring import check_document, score
from mosaic19.inference.storage import cache_bytes
from mosaic19.inference.stream import streamed_layer, skeleton
from mosaic19.inference.wddm import snapshot
from mosaic19.model19 import BASE, Store
from mosaic19.model19.teacher import Teacher, hf
from mosaic19.ple import PLETable
from mosaic19.ple.compact import CompactTable
from mosaic19.ple.compact_hot import CompactHotTable
from .plan import choose
from .sensitivity import size


def faults():
    if os.name!='nt':
        return None
    class Counters(ctypes.Structure):
        _fields_ = [('cb',ctypes.c_uint32),('faults',ctypes.c_uint32),
                    ('values',ctypes.c_size_t*8)]
    c = Counters()
    c.cb = ctypes.sizeof(c)
    if ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(c),c.cb):
        return c.faults
    return None


def telemetry():
    free,total = torch.cuda.mem_get_info()
    return dict(wddm=snapshot(),faults=faults(),free=free,total=total,
                allocated=torch.cuda.memory_allocated(),reserved=torch.cuda.memory_reserved(),
                peak_allocated=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved())


class Table(CompactHotTable):
    def __init__(self,model,ids):
        nn.Module.__init__(self)
        self.base = CompactTable(model)
        source = PLETable(model,device='cpu')
        ids = torch.tensor(sorted(ids),dtype=torch.long)
        self.register_buffer('hot_ids',ids.int().cuda())
        self.register_buffer('hot_bytes',source.raw_rows(ids).cuda())
        self.register_buffer('hot_scale',torch.tensor([source.multiplier],device='cuda',dtype=torch.bfloat16))
        self.storage_bytes = size(self)


def compress(mod,bits):
    for name,child in list(mod.named_children()):
        if isinstance(child,nn.Linear) and min(child.weight.shape)>=256 and name!='gate':
            assert child.bias is None
            setattr(mod,name,Packed(child.weight,bits))
        elif not isinstance(child,Experts):
            compress(child,bits)
    return mod


def assemble(a,emit):
    model = a.root/'model'
    manifest,*rows = map(json.loads,Path('summaries/d_local.jsonl').read_text().splitlines())
    ranks = Path('summaries/d_rank.json').read_bytes()
    data = json.loads(ranks)
    assert manifest['docs']==data['meta']
    base,adapt = [choose(rows,data['energies'],a.quota,flag) for flag in (False,True)]
    bits = (adapt if a.scheme in ('adaptive','dense') else base)['dense']
    selected = (adapt if a.scheme in ('adaptive','experts') else base)['selected']
    dp = None
    dp_sha = None
    checkpoints = {}
    for spec in a.hybrid:
        layer_id,filename = spec.split('=',1)
        layer_id = int(layer_id)
        assert a.dp and 0<=layer_id<40 and layer_id not in checkpoints
        checkpoints[layer_id] = Path(filename)
    if a.dp:
        from mosaic20.controls.stream import load_dp, size as dp_size
        raw = a.dp.read_bytes()
        dp_sha = hashlib.sha256(raw).hexdigest()
        dp = json.loads(raw)
        assert set(dp)==set(map(str,range(40)))
        if a.protect:
            from .protect import load as protect
            assert not checkpoints and a.scheme=='uniform' and not a.cpu
            dp,bits,meta = protect(rows,dp,a.dp)
            if a.protect=='base':
                bits = [4]*40
            emit('protect',source_sha=dp_sha,**meta)
            dp_sha = hashlib.sha256(json.dumps(dp,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        expected = sum(dp_size(row) for row in dp.values())
        assert 0 < expected <= 32220119040//3
        selected = None
    hot = data['hot']
    from .hot import even, mixed
    train_sha = None
    if a.mixed_hot:
        hot,train_sha = mixed(model,Path('data/train.jsonl'))
    if a.hot3:
        assert a.mixed_hot and not a.cpu and a.hot>0
    count = min(a.hot*132//54 if a.hot3 else a.hot,len(hot))
    if a.scheme in ('adaptive','ple'):
        hot = hot[:count]
    elif a.mixed_hot or dp is not None:
        hot = even(hot,count)
    else:
        hot = sorted(hot)[::max(1,len(hot)//max(count,1))][:count]
    emit('plan',train_sha=train_sha,dp_sha=dp_sha,dp=dp,rank_sha=hashlib.sha256(ranks).hexdigest(),dense=bits,selected=selected,
         q3_rows=len(hot) if a.hot3 else 0,exact_rows=0 if a.cpu or a.hot3 else len(hot),hot_sha=hashlib.sha256(json.dumps(sorted(hot)).encode()).hexdigest())
    t = Teacher(model,ple_factory=lambda _:nn.Identity())
    with torch.device('meta'):
        m = hf.Qwen4MoeTextModel(t.config)
    m.rotary_emb = t.rotary
    with Store(model) as st:
        m.embed_tokens = Packed(st.get(BASE+'embed_tokens.weight'),4,embed=True)
        head = Packed(st.get('lm_head.weight'),4)
    m.hyper_connection_mixer = compress(t.mixer(),4)
    for i in range(40):
        if dp is None:
            layer = streamed_layer(t,i,2,selected[i])
            compress(layer,bits[i])
        else:
            layer,_ = skeleton(t,i)
            compress(layer,bits[i])
            if i in checkpoints:
                from mosaic20.controls.stream import load_hybrid
                path = checkpoints[i]
                with path.open('rb') as f:
                    digest = hashlib.file_digest(f,'sha256').hexdigest()
                with path.open('rb') as f:
                    checkpoint = torch.load(f,map_location='cpu',weights_only=True)
                    alt_bits = checkpoint.pop('bits')
                    correction = 'bias' if set(checkpoint)=={'bias'} else 'bank'
                    del checkpoint
                layer.mlp.experts = load_hybrid(model,i,path,batch=4)
                with path.open('rb') as f:
                    assert hashlib.file_digest(f,'sha256').hexdigest()==digest
                live = size(layer.mlp.experts)
                expected += live-dp_size(dp[str(i)])
                tensors = {key:dict(dtype=str(t.dtype),shape=list(t.shape),bytes=t.nbytes)
                           for key,t in layer.mlp.experts.state_dict().items()}
                assert live==sum(t['bytes'] for t in tensors.values()) and live>=dp_size(alt_bits)
                emit('hybrid',i=i,sha256=digest,bits=alt_bits,payload=live,
                     correction=correction,correction_bytes=live-dp_size(alt_bits),
                     bits_sha=hashlib.sha256(bytes(alt_bits)).hexdigest(),tensors=tensors)
            else:
                layer.mlp.experts = load_dp(model,i,plan=dp,batch=4)
        m.layers[i] = layer
        if i%5==4:
            emit('layer',i=i,allocated=torch.cuda.memory_allocated())
    torch.cuda.empty_cache()
    if a.hot3:
        from .hot3 import Table3
        table = Table3(model,hot)
    else:
        table = PLETable(model) if a.cpu else (Table(model,hot) if hot else CompactTable(model))
    m.layers[1].ple.ple_embedding.ngram_embedding = table
    m.eval()
    torch.cuda.empty_cache()
    for mod in (m,head):
        assert all(x.is_cuda for x in [*mod.parameters(),*mod.buffers()])
    routed = sum(size(layer.mlp.experts) for layer in m.layers)
    assert routed==(expected if dp is not None else 8556380160+40*(512+a.quota*393216))
    backing = {}
    for mod in (m,head):
        for x in [*mod.parameters(),*mod.buffers()]:
            st = x.untyped_storage()
            backing[st.data_ptr()] = st.nbytes()
    emit('loaded',weight_storage=sum(backing.values()),cuda_weights=size(m)+size(head),routed=routed,ple_cuda=size(table),
         ple_cpu_mmap=table.storage_bytes if a.cpu else 0,**telemetry())
    return m,head


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


def bench(m,head,ids,n,chunk):
    torch.cuda.reset_peak_memory_stats()
    before = telemetry()
    cache = None
    start = now()
    for segment in ids.split(chunk,dim=1):
        state = m(input_ids=segment,cache=cache,use_cache=True)
        cache = state.cache
    prefill = now()
    token = head(state.last_hidden_state[:,-1]).argmax(-1,keepdim=True)
    first = now()
    tokens = [token]
    blocks = []
    last = first
    for i in range(n):
        state = m(input_ids=token,cache=cache,use_cache=True)
        cache = state.cache
        token = head(state.last_hidden_state[:,-1]).argmax(-1,keepdim=True)
        tokens.append(token)
        if (i+1)%32==0 or i+1==n:
            end = now()
            blocks.append((end-last)/((i%32)+1))
            last = end
    after = telemetry()
    assert int(cache.get_seq_length())==ids.shape[1]+n
    storage = cache_bytes(cache)
    return dict(context=ids.shape[1],decode=n,ttft=first-start,prefill=prefill-start,
                tps=n/(last-first),block_seconds_per_token=blocks,cache=storage,
                generated=torch.cat(tokens,dim=1)[0].tolist(),before=before,after=after)


def docs(tok,path,split):
    for line in (path/(split+'.jsonl')).read_text('utf-8-sig').splitlines():
        doc = json.loads(line)
        check_document(doc,split)
        yield doc,tok.encode(doc['text'],add_special_tokens=False).ids


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('E:/MosaicXIX'))
    p.add_argument('--tag',required=True)
    p.add_argument('--scheme',choices=['uniform','adaptive','dense','experts','ple'],required=True)
    p.add_argument('--dp',type=Path)
    p.add_argument('--hybrid',nargs='+',default=[],metavar='LAYER=CHECKPOINT')
    p.add_argument('--quota',type=int,default=96)
    p.add_argument('--protect',choices=['dense','base'])
    p.add_argument('--hot3',action='store_true')
    p.add_argument('--mixed-hot',action='store_true')
    p.add_argument('--hot',type=int,default=8192)
    p.add_argument('--cpu',action='store_true')
    p.add_argument('--docs',type=int,default=18)
    p.add_argument('--contexts',type=int,nargs='*',default=[2048,8192])
    p.add_argument('--chunk',type=int,default=256)
    p.add_argument('--decode',type=int,default=128)
    p.add_argument('--reps',type=int,default=3)
    a = p.parse_args()
    assert a.tag.isidentifier() and a.decode>0 and (not a.protect or a.dp)
    torch.manual_seed(19)
    start = time.monotonic()
    def emit(event,**metrics):
        row = dict(event=event,seconds=time.monotonic()-start,pid=os.getpid(),**metrics)
        line = json.dumps(row,default=str,allow_nan=False)
        with Path('summaries',a.tag+'.jsonl').open('a',encoding='utf8') as f:
            print(line,file=f)
        print(line[:320],flush=True)
    emit('start',seed=19,args=vars(a),torch=torch.__version__,**telemetry())
    tok = Tokenizer.from_file(str(a.root/'model/tokenizer.json'))
    tok.no_padding()
    tok.no_truncation()
    m,head = assemble(a,emit)
    original = hf.eager_attention_forward
    def hybrid(mod,query,*args,**kwargs):
        return (original if query.shape[2]==1 else head_sliced)(mod,query,*args,**kwargs)
    with patch.object(hf,'eager_attention_forward',hybrid):
        for folder in ['data']:
            for i,(doc,tokens) in enumerate(docs(tok,Path(folder),'dev')):
                if i>=a.docs:
                    break
                ids = torch.tensor([tokens[:256]],device='cuda')
                h = m(input_ids=ids,use_cache=False).last_hidden_state[0,:-1]
                emit('dev',id=doc['id'],corpus=folder,domain=doc['domain'],**score(head,h,ids))
                del h
        if a.contexts:
            doc,seq = next((d,s) for d,s in docs(tok,a.root/'prose/data','train') if len(s)>=max(a.contexts))
            emit('prompt',id=doc['id'],sha256=doc['sha256'])
            for n in a.contexts:
                ids = torch.tensor([seq[:n]],device='cuda')
                torch.cuda.empty_cache()
                emit('warmup',**bench(m,head,ids,4,a.chunk))
                for rep in range(a.reps):
                    emit('bench',rep=rep,**bench(m,head,ids,a.decode,a.chunk))
    emit('done',**telemetry())


if __name__=='__main__':
    main()
