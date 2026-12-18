import unittest
import torch
from torch.nn import functional as F
from . import dequant, expert
from .capture import capture
from .metrics import score, aggregate


class Smoke(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)

    def test_blocks(self):
        w = torch.randn(256,384).to(torch.float8_e4m3fn)
        s = torch.rand(2,3)
        expected = (w.float()*s.repeat_interleave(128,0).repeat_interleave(128,1)).bfloat16()
        self.assertTrue(torch.equal(dequant(w,s),expected))
        with self.assertRaises(ValueError):
            dequant(w,s.T)

    def test_capture(self):
        mod = torch.nn.Module()
        mod.num_experts = 4
        mod.gate_up_proj = torch.randn(4,16,32).bfloat16()
        mod.down_proj = torch.randn(4,32,8).bfloat16()
        x = torch.randn(7,32).bfloat16()
        p,ids = torch.rand(7,4).topk(2)
        p = p.bfloat16()
        g,u = mod.gate_up_proj.chunk(2,1)
        dense = torch.stack([expert(x,g[i],u[i],mod.down_proj[i]) for i in range(4)],dim=1)
        y = dense[torch.arange(len(x))[:,None],ids]
        row = capture(mod,(x,ids,p),(y*p[:,:,None]).sum(1))
        self.assertTrue(torch.equal(row["y"],y))
        from .energy import reduce_energy
        sums,counts = reduce_energy(row,4)
        expected = torch.zeros(4,dtype=torch.float64)
        for j in range(len(x)):
            for r in range(2):
                expected[ids[j,r]] += (y[j,r].double()*p[j,r]).square().sum()
        torch.testing.assert_close(sums,expected)
        self.assertEqual(int(counts.sum()),14)

    def test_metrics(self):
        ids = torch.tensor([[1,3,4,1,2]])
        h = torch.randn(1,5,6)
        head = torch.nn.Linear(6,5)
        r = score(head,dict(teacher=h,copy=h,bad=-h),ids,chunk=3)
        self.assertEqual(r["teacher"],r["copy"])
        self.assertGreater(r["bad"]["kl_sum"],0)
        expected = F.cross_entropy(head(h[0,:-1]),ids[0,1:]).exp()
        self.assertAlmostEqual(aggregate([r["copy"]])["ppl"],expected.item(),places=5)

    def test_shared_prefix(self):
        from types import SimpleNamespace
        from .network import run_layers
        class Stub:
            config = SimpleNamespace(num_hidden_layers=3)
            device = 'cpu'
            def embed(self,ids):
                return ids.clone()
            def layer(self,i):
                return SimpleNamespace(mlp=SimpleNamespace(experts=1))
            def step(self,layer,h,ids):
                return h+layer.mlp.experts
        values = run_layers(Stub(),[torch.tensor([[1]])],
                            {"a":{0:3,2:4},"b":{1:5}},lambda v,i,source:v,lambda i:None)
        self.assertEqual({k:batch[0].item() for k,batch in values.items()},
                         {"teacher":4,"a":9,"b":8})

    def test_compressed_prefix(self):
        from types import SimpleNamespace
        from .network import run_layers
        from .plans import model_plan
        cfg = model_plan(176,"prefix")
        self.assertEqual(cfg["first_three"][0],"runs/bank/L00_K176_S2_R0_all_q4x131.pt")
        self.assertEqual(cfg["refit"][20],"runs/bank/L20_K176_S2_R0_refit_q4x131.pt")
        class Stub:
            config = SimpleNamespace(num_hidden_layers=3)
            device = 'cpu'
            calls = 0
            def embed(self,ids):
                return ids.clone()
            def layer(self,i):
                return SimpleNamespace(mlp=SimpleNamespace(experts=1))
            def step(self,layer,h,ids):
                self.calls += 1
                return h+layer.mlp.experts
        t = Stub()
        values = run_layers(t,[torch.tensor([[0]])],
                            {"a":{0:3,2:4},"b":{0:3}},lambda v,i,source:v,lambda i:None)
        self.assertEqual({k:batch[0].item() for k,batch in values.items()},
                         {"teacher":3,"a":8,"b":5})
        self.assertEqual(t.calls,7)

    def test_masks_and_direct_kl(self):
        from .ablate import coefficients
        from .ablation_table import contrasts
        ids = torch.tensor([[1,0],[0,1],[1,0]])
        coef = torch.tensor([[1.,.25],[.3,.4],[-.5,.75]])
        masks,member = coefficients(ids,coef,torch.tensor([2,0]))
        self.assertEqual(member.tolist(),[True,False,True])
        self.assertTrue(torch.equal(masks["diagonal"],torch.tensor([[1.,0.],[0.,0.],[0.,.75]])))
        self.assertTrue(torch.equal(masks["drop_noncenters"][2],coef[2]))
        rows = [dict(domain="prose",metrics=dict(teacher=dict(nll=2,kl_sum=0,targets=2),
                                                 diagonal=dict(nll=2,kl_sum=.1,targets=2)),
                     direct_kl_sum={"teacher_to_diagonal":.1}) for _ in range(4)]
        result = next(contrasts(rows))
        self.assertEqual(result["ppl_pct"],0)
        self.assertEqual(result["direct_kl_lo"],.05)
