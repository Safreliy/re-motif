"""Check both gradient paths and hard-address export."""
from copy import deepcopy
import unittest
import torch
from .test_bank import tiny
from .select import select,statistics
from .packed import pack
from .kd import Controller


class TestController(unittest.TestCase):
    def test_modes(self):
        torch.manual_seed(90)
        torch.set_num_threads(1)
        teacher = tiny()
        x = [torch.randn(3,16) for _ in range(3)]
        mapping = select(statistics(teacher,x,8),20,"function")
        for mode in ('joint','bank','address'):
            model = pack(deepcopy(teacher),mapping['routes'])
            ctrl = Controller(model,mapping,mode)
            pred = [l.feed_forward_chunk(a) for a,l in zip(x,model.encoder.layer)]
            for l,a,p in zip(model.encoder.layer,x,pred):
                torch.testing.assert_close(l(a),p)
            loss = sum((l(a)-p).square().mean() for a,l,p in zip(x,teacher.encoder.layer,pred))
            loss.backward()
            if mode!='bank':
                self.assertGreater(ctrl.logits.grad.abs().sum(),0)
                ctrl.logits.data[:,1] = 10
            if mode!='address':
                self.assertGreater(ctrl.delta.grad.abs().sum(),0)
                ctrl.delta.data -= ctrl.delta.grad
            before = [l.feed_forward_chunk(a) for a,l in zip(x,model.encoder.layer)]
            ctrl.freeze(model)
            for a,l,p in zip(x,model.encoder.layer,before):
                torch.testing.assert_close(l(a),p)


if __name__=='__main__':
    unittest.main()
