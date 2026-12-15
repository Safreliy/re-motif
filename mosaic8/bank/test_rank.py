"""Check the retrieval VJP and compare physical exports for B4/B5."""
import copy
import unittest

import torch
import torch.nn.functional as F

from . import bake
from .bench import encode
from .fisher import probe,response,propose
from .gates import train,randomize
from .packed import pack
from .residual import apply,adapt


class TestRank(unittest.TestCase):
    def test_train(self):
        from transformers import XLMRobertaConfig, AutoModel
        torch.set_num_threads(1)
        torch.manual_seed(808)
        cfg = XLMRobertaConfig(hidden_size=16,intermediate_size=64,num_hidden_layers=3,
                               num_attention_heads=4,vocab_size=32,max_position_embeddings=32)
        ref = AutoModel.from_config(cfg).eval().requires_grad_(False)
        batch = dict(input_ids=torch.randint(2,32,(6,12)),attention_mask=torch.ones(6,12))
        docs = F.normalize(torch.randn(64,16))
        x,dy = probe(ref,batch,docs,torch.Generator())
        layer = ref.encoder.layer[1]
        effect = response(layer,x[1],dy[1]).sum(1)
        base = layer.output.dense(layer.intermediate(x[1]))-layer.output.dense.bias
        torch.testing.assert_close(effect,(base*dy[1]).sum((1,2)))
        stats = [(i,torch.eye(n,dtype=torch.double)) for i,n in ((0,16),(0,24),(1,16))]
        spec = propose(torch.arange(24).view(3,8),stats,37.5,8)
        mapping = adapt(spec,stats,'omp_refit')
        z = encode(ref,batch)
        batches = [(batch,z,docs[None].expand(6,-1,-1))]*2
        for mode in ('cross','random','private','refit','cross_only'):
            m = randomize(mapping,13) if mode=='random' else mapping
            model = pack(copy.deepcopy(ref),m['routes'])
            tuned,_ = train(model,m,batches,mode,.005,.25,.03)
            a = apply(copy.deepcopy(ref),tuned)
            b = bake(copy.deepcopy(ref),tuned['routes'],tuned['gains'])
            torch.testing.assert_close(encode(a,batch),encode(b,batch))


if __name__=='__main__':
    unittest.main()
