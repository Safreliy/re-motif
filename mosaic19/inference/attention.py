"""Memory-bounded eager attention for the official indexed Qwen4 text mask."""
import torch


def head_sliced(module,query,key,value,attention_mask,scaling,dropout=0.,**kwargs):
    # Model already constructed the complete causal, top-k additive mask.
    # Keep original BF16 scores, scaling and float32 softmax. No returned
    # probability matrix needed in text-only inference.
    assert not module.training and dropout==0.
    assert attention_mask is not None and attention_mask.dtype.is_floating_point
    assert query.shape[1]==key.shape[1]*module.num_key_value_groups
    group = module.num_key_value_groups
    out = torch.empty_like(query)
    for i in range(key.shape[1]):
        k = key[:,i:i+1].transpose(-2,-1)
        v = value[:,i:i+1]
        for j in range(0,group,2):
            s = slice(i*group+j,i*group+min(j+2,group))
            m = attention_mask if attention_mask.shape[1]==1 else attention_mask[:,s]
            scores = (query[:,s] @ k)*scaling
            scores = scores + m
            prob = scores.softmax(-1,dtype=torch.float32).to(query.dtype)
            out[:,s] = prob @ v
            del scores,prob
    return out.transpose(1,2).contiguous(),None


def compare(m,doc,stream,n,chunk,steps,emit):
    from unittest.mock import patch
    from ..model19.teacher import hf
    original = hf.eager_attention_forward
    records = []

    def same_input(*args,**kwargs):
        ref = original(*args,**kwargs)[0]
        sliced = head_sliced(*args,**kwargs)
        diff = sliced[0].float()-ref.float()
        records.append(dict(layer=args[0].layer_idx,q=args[1].shape[-2],kv=args[2].shape[-2],
                            max_abs=diff.abs().max().item(),
                            rel_l2=(diff.norm()/ref.float().norm().clamp_min(1e-20)).item()))
        return sliced

    def run():
        h = m(input_ids=doc,use_cache=False).last_hidden_state
        outputs = []
        cache = None
        for part in (*stream[:,:n].split(chunk,dim=1),*stream[:,n:n+steps].split(1,dim=1)):
            state = m(input_ids=part,cache=cache,use_cache=True)
            cache = state.cache
            outputs.append(state.last_hidden_state[:,-1].clone())
        return h,torch.cat(outputs)

    base = run()
    with patch.object(hf,'eager_attention_forward',same_input):
        alt = run()
    assert records
    for key,x,y in zip(('document','continuation'),base,alt):
        diff = (x.float()-y.float()).norm(dim=-1)/x.float().norm(dim=-1).clamp_min(1e-20)
        emit('output_difference',case=key,rel_l2=diff.flatten().tolist())
    emit('kernel_difference',comparisons=records)
