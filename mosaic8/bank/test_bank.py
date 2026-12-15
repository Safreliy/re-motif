"""CPU unit tests. Use real transformers layers when testing offline state reload."""
import unittest
from copy import deepcopy
import torch
from torch import nn

from . import bake
from .select import statistics, select, reorder, activation_order, prune
from .packed import pack, storage, attach, Bank
from .verify import evaluate_block_sum


class Intermediate(nn.Module):
    def __init__(self):
        super().__init__()
        self.dense = nn.Linear(16, 64)
        self.intermediate_act_fn = nn.GELU()

    def forward(self,x):
        return self.intermediate_act_fn(self.dense(x))


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.intermediate = Intermediate()
        self.output = nn.Module()
        self.output.dense = nn.Linear(64,16)
        self.output.LayerNorm = nn.LayerNorm(16)

    def forward(self,x):
        return self.output.LayerNorm(x+self.output.dense(self.intermediate(x)))


def tiny():
    m = nn.Module()
    m.encoder = nn.Module()
    m.encoder.layer = nn.ModuleList(Layer() for _ in range(3))
    return m.eval()


class Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(80)
        self.model = tiny()
        self.x = [torch.randn(8,16) for _ in range(3)]
        self.stats = statistics(self.model,self.x,8)

    def test_extract_order(self):
        perm = reorder(deepcopy(self.model), activation_order(self.model,self.x))
        for l,x,p in zip(self.model.encoder.layer,self.x,perm.encoder.layer):
            torch.testing.assert_close(l(x),p(x))
            for grouping in ('contiguous','activity_norm'):
                torch.testing.assert_close(l(x),evaluate_block_sum(l,x,8,grouping))

    def test_budget(self):
        for mode in ('random','weight','response','function','intra','inter','forced','prune'):
            result = select(self.stats,20,mode)
            routes = torch.tensor(result['routes'])
            self.assertEqual(len(routes.unique()),19)
            if mode=='prune':
                m = prune(deepcopy(self.model),routes)
                self.assertEqual(sum(l.intermediate.dense.out_features for l in m.encoder.layer),19*8)
                for l,x in zip(m.encoder.layer,self.x):
                    self.assertEqual(l(x).shape,x.shape)
            else:
                # Ensure each recorded local cost uses this receiver's activations.
                values = []
                for addr in result['selected']:
                    i,j = divmod(addr,8)
                    row = torch.arange(24).reshape(3,8)
                    row[i,j] = routes[i,j]
                    m = bake(deepcopy(self.model),row)
                    x = self.x[i]
                    values.append((m.encoder.layer[i](x)-self.model.encoder.layer[i](x)).square().mean())
                self.assertAlmostEqual(torch.stack(values).mean().item(),result['mean_pair_ln'],places=6)

    def test_physical(self):
        r = torch.arange(24).reshape(3,8)
        r[0,1] = r[2,4] = 2
        repeated = bake(deepcopy(self.model),r)
        shared = pack(deepcopy(self.model),r)
        a = storage(shared)
        self.assertEqual(a['unique'],22)
        self.assertEqual(a['original_dense'],sum(p.nbytes for p in self.model.parameters()))
        self.assertEqual(a['packed'],sum(p.nbytes for p in shared.state_dict().values()))
        self.assertEqual(a['within_layer_repeats'],1)
        self.assertEqual(a['cross_layer_repeats'],1)
        state = shared.state_dict()
        new = attach(tiny(), Bank(*(torch.empty_like(state['bank.'+name])
                                    for name in ('wi','bi','wo','addresses'))))
        new.load_state_dict(state,strict=True,assign=True)
        for x,p,s,z in zip(self.x,repeated.encoder.layer,shared.encoder.layer,new.encoder.layer):
            torch.testing.assert_close(p(x),s(x))
            torch.testing.assert_close(p(x),z(x))
            self.assertIs(z.intermediate.dense.bank,new.bank)


if __name__ == '__main__':
    unittest.main()
