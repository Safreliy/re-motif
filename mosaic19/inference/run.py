"""Real Qwen4 text inference, from the XIX workspace root."""
import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import torch
from torch import nn
from .scoring import check_document, score

from .storage import cache_bytes
from .wddm import snapshot
from .packed import Experts, Packed
from ..model19 import Store, BASE
from ..model19.teacher import Teacher, hf


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


def memory():
    free,total = torch.cuda.mem_get_info()
    return dict(allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved(),
                peak_allocated=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved(), physical_used=total-free,total=total)


def compress(mod,bits):
    for name,child in list(mod.named_children()):
        if isinstance(child,nn.Linear) and min(child.weight.shape)>=256 and name!='gate':
            assert child.bias is None
            setattr(mod,name,Packed(child.weight,bits))
        elif not isinstance(child,Experts):
            compress(child,bits)
    return mod


def size(mod,device=None):
    parts = list(mod.parameters())+list(mod.buffers())
    assert all(x.device.type in ("cpu","cuda") for x in parts)
    return sum(x.numel()*x.element_size() for x in parts if device is None or x.device.type==device)


def load(a, emit):
    t = Teacher(a.model,ple_factory=lambda _: nn.Identity())
    with torch.device('meta'):
        m = hf.Qwen4MoeTextModel(t.config)
    m.rotary_emb = t.rotary
    start = now()
    with Store(a.model) as st:
        m.embed_tokens = Packed(st.get(BASE+'embed_tokens.weight'),a.dense,embed=True)
        head = Packed(st.get('lm_head.weight'),a.dense) if a.depth==40 else nn.Identity()
    m.hyper_connection_mixer = compress(t.mixer(),a.dense) if a.depth==40 else nn.Identity()
    if a.dp:
        from .frozen import plan_file, PLAN_BYTES
        plan_path = plan_file(a.dp_plan) if getattr(a,"dp_plan",None) else Path('summaries/dp_plan.json')
        plan_digest = hashlib.sha256(plan_path.read_bytes()).hexdigest()
        emit('dp_plan',sha256=plan_digest)
    if a.upgrade:
        raw = Path('summaries/energy.json').read_bytes()
        energy = json.loads(raw)['energy']
        assert len(energy)>=a.depth
        emit('calibration',energy_sha256=hashlib.sha256(raw).hexdigest())
    for i in range(a.depth):
        selected = None
        if a.upgrade:
            row = energy[i]
            if len(row)!=256 or not all(math.isfinite(v) and v>=0 for v in row) or not sum(row):
                raise ValueError(f'Invalid calibration energies at layer {i}')
            selected = sorted(range(256),key=lambda j:-row[j])[:a.upgrade]
        if a.dp:
            from .stream import skeleton
            from ..controls.packed import load_dp
            layer,_ = skeleton(t,i)
            layer.mlp.experts = load_dp(a.model,i,device='cuda',plan=plan_path)
            assert size(layer.mlp.experts)<=268500992
        elif a.bank:
            from .stream import skeleton
            from .bank import from_file
            path = Path('runs/bank')/f'L{i:02}_{a.bank}.pt'
            layer,_ = skeleton(t,i)
            layer.mlp.experts = from_file(path,group=a.group,cap=a.cap)
            layer.mlp.experts.ordered = a.ordered_bank
            with path.open('rb') as f:
                emit('bank',layer=i,path=str(path),sha256=hashlib.file_digest(f,'sha256').hexdigest())
        elif a.stream:
            from .stream import streamed_layer
            layer = streamed_layer(t,i,a.bits,selected)
        else:
            layer = t.layer(i)
            ex = layer.mlp.experts
            layer.mlp.experts = Experts(ex.gate_up_proj,ex.down_proj,a.bits,selected=selected)
            del ex
        if i < a.cpu_layers:
            layer.mlp.experts.cpu()
        m.layers[i] = compress(layer,a.dense)
        emit('layer',layer=i,q3_ids=selected,bytes_no_ple_table=size(layer),load_elapsed=now()-start)
    if a.dp and hashlib.sha256(plan_path.read_bytes()).hexdigest()!=plan_digest:
        raise RuntimeError('DP plan changed during assembly')
    if getattr(a,'dp_plan',None):
        actual = sum(size(layer.mlp.experts) for layer in m.layers[:a.depth])
        if actual != PLAN_BYTES[a.dp_plan] or actual*3 > 32220119040:
            raise ValueError(f'Unexpected DP6 routed storage {actual}')
    del m.layers[a.depth:]
    if a.depth>1:
        from ..ple import PLETable
        torch.cuda.empty_cache()
        if a.compact_ple and a.hot:
            from ..ple.compact_hot import CompactHotTable
            table = CompactHotTable(a.model,device='cuda')
        elif a.compact_ple:
            from ..ple.compact import CompactTable
            table = CompactTable(a.model,device='cuda')
        elif a.hot:
            from ..ple.hybrid import HotTable
            table = HotTable(a.model,device='cuda')
        elif a.ple_head is not None:
            from ..ple.hybrid import HybridTable
            table = HybridTable(a.model,head=a.ple_head,device='cuda')
        else:
            table = PLETable(a.model,bits=a.ple,device='cuda')
        m.layers[1].ple.ple_embedding.ngram_embedding = table
        if a.compact_ple and a.hot:
            if (table.ids_sha256 != '0ffd5b3f75741c1a08cb66d1b0ba782de2c833878511599947306c5d6b68dea5'
                or table.rows_sha256 != '993fcd1ffb75d2b9fd87049425a7475375c36e295759c8257cb889905aa061fe'):
                raise ValueError('Hot rows differ from job 318')
            emit('hot_rows',ids_sha256=table.ids_sha256,rows_sha256=table.rows_sha256)
        emit('ple',registered_cuda=size(table,'cuda'))
    m.eval()
    torch.cuda.empty_cache()
    offload = m.layers[1].ple.ple_embedding.ngram_embedding.storage_bytes if a.depth>1 and not a.ple else 0
    assert size(m,'cpu') == sum(size(layer.mlp.experts) for layer in m.layers[:a.cpu_layers])
    emit('loaded',seconds=now()-start,registered_bytes=size(m)+size(head),ple_cpu_bytes=offload,
         registered_cuda=size(m,'cuda')+size(head,'cuda'),registered_cpu=size(m,'cpu'),
         experts_bytes=sum(size(layer.mlp.experts) for layer in m.layers))
    return m,head


def documents(a,root):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(Path(a.model)/'tokenizer.json'))
    tok.no_truncation()
    tok.no_padding()
    for line in (root/'data/dev.jsonl').read_text(encoding='utf-8-sig').splitlines()[:a.docs]:
        doc = json.loads(line)
        check_document(doc,'dev')
        ids = tok.encode(doc['text'],add_special_tokens=False).ids[:256]
        assert len(ids)>=2
        yield doc['id'],torch.tensor([ids],device='cuda')


def timed_prompt(a,emit):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(Path(a.model)/'tokenizer.json'))
    tok.no_truncation()
    tok.no_padding()
    longest = max(a.contexts)+(a.decode if a.depth<40 else 0)
    with Path('prose/data/train.jsonl').open(encoding='utf-8-sig') as f:
        for line in f:
            doc = json.loads(line)
            check_document(doc,'train')
            ids = tok.encode(doc['text'],add_special_tokens=False).ids
            if len(ids)>=longest:
                emit('prompt',id=doc['id'],sha256=doc['sha256'],tokens=len(ids))
                return torch.tensor([ids[:longest]],device='cuda')
    raise ValueError('No sufficiently long prose train document')


def cache_probe(m,ids):
    # Use a prefix with both indexed attention and the two extra PLE states.
    # Position 64 tests continuation across a recurrent chunk boundary.
    assert ids.shape[1]>=65
    baseline = m(input_ids=ids[:,:65],use_cache=False).last_hidden_state.float()
    first = m(input_ids=ids[:,:32],use_cache=True)
    second = m(input_ids=ids[:,32:64],cache=first.cache,use_cache=True)
    last = m(input_ids=ids[:,64:65],cache=second.cache,use_cache=True)
    cached = torch.cat([r.last_hidden_state for r in (first,second,last)],dim=1).float()
    err = (cached-baseline).norm(dim=-1)/baseline.norm(dim=-1).clamp_min(1e-20)
    return dict(cache_tokens=int(last.cache.get_seq_length()),storage=cache_bytes(last.cache),
                first_rel_max=err[:,:32].max().item(),second_rel_max=err[:,32:64].max().item(),
                decode_rel=err[0,64].item(),rms=baseline.square().mean().sqrt().item())


def partial_benchmark(m,stream,n,steps,chunk):
    torch.cuda.reset_peak_memory_stats()
    start = now()
    cache = None
    for segment in stream[:,:n].split(chunk,dim=1):
        result = m(input_ids=segment,cache=cache,use_cache=True)
        cache = result.cache
    first = now()
    for segment in stream[:,n:n+steps].split(1,dim=1):
        result = m(input_ids=segment,cache=cache,use_cache=True)
        cache = result.cache
    end = now()
    assert int(cache.get_seq_length())==n+steps
    return dict(context=n,chunk=chunk,prefill=first-start,step_ms=1000*(end-first)/steps,
                seen=n+steps,cache_storage=cache_bytes(cache),wddm=snapshot(),
                rms=result.last_hidden_state.float().square().mean().sqrt().item())


def benchmark(m,head,ids,n,chunk):
    torch.cuda.reset_peak_memory_stats()
    start = now()
    cache = None
    for segment in ids.split(chunk,dim=1):
        result = m(input_ids=segment,cache=cache,use_cache=True)
        cache = result.cache
    prefill = now()
    token = head(result.last_hidden_state[:,-1]).argmax(-1,keepdim=True)
    first = now()
    outputs = [token]
    for _ in range(n):
        result = m(input_ids=token,cache=result.cache,use_cache=True)
        token = head(result.last_hidden_state[:,-1]).argmax(-1,keepdim=True)
        outputs.append(token)
    end = now()
    return dict(context=ids.shape[1],wddm=snapshot(),cache_storage=cache_bytes(result.cache),
                cache_tokens=int(result.cache.get_seq_length()),physical_used_end=memory()["physical_used"],
                prefill=prefill-start,ttft=first-start,
                decode_ms=(end-first)*1000/n,generated=torch.cat(outputs,1)[0].tolist())


@torch.inference_mode()
def main(argv=None, *, frozen_split=None, release=None):
    p = argparse.ArgumentParser()
    p.add_argument('--model',default='model')
    p.add_argument('--depth',type=int,default=40,choices=range(1,41))
    p.add_argument('--bank',help='Load B3 packed banks; e.g. K192_S2_R0_all_q4x80')
    p.add_argument('--dp',action='store_true',help='Packed control from controls.packed')
    p.add_argument('--dp-plan',choices=['m8','m12'])
    p.add_argument('--cap',type=int,default=0,help='Top components after summing route coefficients')
    p.add_argument('--group',type=int,default=4)
    p.add_argument('--stream',action='store_true',help='Load at most eight BF16 experts per group')
    p.add_argument('--bits',type=int,default=2,choices=(2,3,4,8))
    p.add_argument('--upgrade',type=int,default=0,help='Upgrade N high-energy q2 experts per layer to q3')
    p.add_argument('--dense',type=int,default=4,choices=(3,4,8))
    p.add_argument('--ple',type=int,default=1)
    extra = p.add_mutually_exclusive_group()
    p.add_argument('--compact-ple',action='store_true',help='PLE sign bits with 4-bit row scales')
    extra.add_argument('--hot',action='store_true')
    extra.add_argument('--ple-head',type=int,choices=range(16))
    p.add_argument('--cpu-layers',type=int,default=0,help='Number of leading layers with CPU packed experts')
    p.add_argument('--prose',action='store_true',help='Also measure separate prose dev PPL')
    p.add_argument('--diagnose',action='store_true')
    p.add_argument('--probe',action='store_true',help='Compare cached 32+32+1 and uncached 65-token prefix')
    p.add_argument('--sql',action='store_true',help='Run common SQL dev MCQ after PPL')
    p.add_argument('--docs',type=int,default=4)
    p.add_argument('--contexts',type=int,nargs='*',default=[64])
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--decode',type=int,default=8)
    p.add_argument('--profile-chunks',type=int,nargs='+',help='Partial-model forced continuation using real text')
    p.add_argument('--compare-attn',action='store_true',help='Compare both implementations on exactly the same hidden states')
    p.add_argument('--check-attn',action='store_true',help='Spot check against eager in a partial run')
    p.add_argument('--ordered-bank',action='store_true',help='Avoid unordered FP32 bank reductions')
    p.add_argument('--eager-decode',action='store_true',help='Use official eager for single-token queries with sliced prefill')
    p.add_argument('--sliced-attn',action='store_true',help='Keep at most two heads of scores live')
    p.add_argument('--allocator-guard',action='store_true',help='Bound CUDA allocator to starting free bytes')
    p.add_argument('--chunk',type=int,default=512)
    p.add_argument('--tag',default='pilot')
    a = p.parse_args(argv)
    if a.dp_plan and (not a.dp or a.depth!=40):
        p.error('--dp-plan requires --dp at depth 40')
    if a.dp_plan is None:
        del a.dp_plan
    if frozen_split:
        if frozen_split != 'dev' and not release:
            p.error('Missing conductor release')
        a.frozen_split, a.release = frozen_split, release
    assert not (a.compact_ple and a.ple_head is not None)
    assert (not a.compact_ple and not a.hot and a.ple_head is None) or (a.ple==1 and a.depth>1)
    assert not a.dp or (not a.bank and not a.upgrade and not a.cpu_layers and not a.stream)
    assert not a.cap or (a.bank and a.cap>0)
    assert not a.bank or (not a.upgrade and not a.cpu_layers and not a.stream)
    assert not a.upgrade or (a.bits==2 and 0<a.upgrade<=256)
    assert 0<=a.cpu_layers<=a.depth and a.docs>0 and a.chunk>0 and a.decode>0
    prefix = '' if frozen_split else 'infer_'
    path = Path('summaries')/f'{prefix}{a.tag}.jsonl'
    path.parent.mkdir(exist_ok=True)

    def emit(event,**data):
        if event in ('start','cuda_ready','loaded','sql','cache_probe','partial','total'):
            data['wddm'] = snapshot()
        line = json.dumps(dict(event=event,pid=os.getpid(),utc_ns=time.time_ns(),**data,**memory()),allow_nan=False)
        print(line,flush=True)
        with path.open('a',encoding='utf8') as out:
            out.write(line+'\n')

    assert not a.eager_decode or (a.sliced_attn and not a.check_attn)
    if a.sliced_attn:
        from .attention import head_sliced
        from unittest.mock import patch
        original = hf.eager_attention_forward
        checked = set()
        def compare_once(*args,**kw):
            result = head_sliced(*args,**kw)
            shape = (args[1].shape[2],args[2].shape[2])
            if shape not in checked and (shape[1]<=512 or shape[1] in (2048,8192,8193)):
                ref,_ = original(*args,**kw)
                delta = (result[0].float()-ref.float())
                emit('attn_check',query=shape[0],keys=shape[1],max_abs=delta.abs().max().item(),
                     rel_l2=(delta.norm()/ref.float().norm().clamp_min(1e-20)).item())
                checked.add(shape)
            return result
        if a.check_attn:
            assert a.depth==4
        def hybrid(module,query,*args,**kw):
            fn = original if query.shape[2]==1 else head_sliced
            return fn(module,query,*args,**kw)

        kernel = hybrid if a.eager_decode else head_sliced
        with patch.object(hf,'eager_attention_forward',compare_once if a.check_attn else kernel):
            execute(a,emit)
    else:
        execute(a,emit)


def execute(a,emit):
    torch.manual_seed(1901)
    emit('start',args=vars(a),torch_version=torch.__version__)
    split = getattr(a,"frozen_split",None)
    docs = [] if split else list(documents(a,Path(".")))
    torch.cuda.synchronize()
    if a.allocator_guard:
        free,total = torch.cuda.mem_get_info()
        fraction = (free+torch.cuda.memory_reserved())/torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(fraction,1.0))
        emit('allocator_limit',bytes=free+torch.cuda.memory_reserved())
    emit("cuda_ready")
    if split:
        from ..model19 import frozen
        from .frozen import check_inputs, evaluate
        check_inputs(a,frozen,emit)
    m,head = load(a,emit)
    if split:
        evaluate(m,head,emit,split,frozen)
        return
    if a.compare_attn:
        assert 4<=a.depth<=16 and not a.sliced_attn
        from .attention import compare
        compare(m,docs[0][1],timed_prompt(a,emit),a.contexts[0],a.chunk,a.decode,emit)
    if a.diagnose:
        from .diagnose import diagnose
        diagnose(m,docs[0][1],emit)
    if a.probe:
        assert a.depth>=4
        torch.cuda.reset_peak_memory_stats()
        emit('cache_probe',**cache_probe(m,docs[0][1]))
    if a.depth<40:
        ids = docs[0][1][:,:32]
        h = m(input_ids=ids,use_cache=False).last_hidden_state
        if a.profile_chunks:
            assert 4<=a.depth<40
            stream = timed_prompt(a,emit)
            for ctx in a.contexts:
                for chunk in a.profile_chunks:
                    torch.cuda.empty_cache()
                    for rep in range(-1,a.repeats):
                        emit('forced',rep=rep,**partial_benchmark(m,stream,ctx,a.decode,chunk))
        emit('partial',shape=list(h.shape),rms=h.float().square().mean().sqrt().item())
        return
    corpora = {'pilot':docs}
    if a.prose:
        corpora['prose'] = list(documents(a,Path('prose')))
    # Count only dev forwards. Keep synchronized generation benchmarks uninstrumented.
    counters = [layer.mlp.experts for layer in m.layers] if a.cap else []
    for corpus,docs in corpora.items():
        nll = ntok = correct = 0
        for doc,ids in docs:
            torch.cuda.reset_peak_memory_stats()
            for bank in counters:
                bank.call_log = []
            h = m(input_ids=ids,use_cache=False).last_hidden_state[0,:-1]
            metrics = score(head,h,ids)
            if counters:
                calls = torch.stack([torch.stack(bank.call_log).sum(0) for bank in counters])
                metrics['calls_before_after'] = calls.tolist()
                for bank in counters:
                    bank.call_log = None
                del calls
            nll += metrics['nll']
            ntok += metrics['targets']
            correct += metrics['correct']
            emit('dev',corpus=corpus,id=doc,**metrics)
        emit('total',corpus=corpus,nll=nll,targets=ntok,ppl=math.exp(nll/ntok),accuracy=correct/ntok)
        del h
    if a.sql:
        from ..adapters.sql import evaluate

        def predict(ids,choices):
            prompt = torch.tensor([ids],device='cuda')
            last = m(input_ids=prompt,use_cache=False).last_hidden_state[0,-1]
            rows = head.rows(torch.tensor(choices,device='cuda'))
            return (rows @ last).float().tolist()

        torch.cuda.reset_peak_memory_stats()
        start = now()
        result = evaluate(predict)
        emit('sql',seconds=now()-start,**result)
    if not a.contexts:
        return
    stream = timed_prompt(a,emit)
    for ctx in a.contexts:
        prompt = stream[:,:ctx]
        for rep in range(-1,a.repeats):
            emit('warmup' if rep<0 else 'bench',rep=rep,**benchmark(m,head,prompt,a.decode,a.chunk))


if __name__ == '__main__':
    main()
