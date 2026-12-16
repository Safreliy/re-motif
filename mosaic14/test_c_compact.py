import unittest
import torch

if __package__:
    from .c_compact import Compact, check
    from .test_adaptive import model
else:
    from c_compact import Compact, check
    from test_adaptive import model


class Snapshot(unittest.TestCase):
    def test_equivalent(self):
        for norm in ("rms", "layer"):
            net = model("slow", norm)
            for _ in range(5):
                net(torch.randint(128,(2,16)))
            for amp in (True, False):
                r = check(net, amp)
                self.assertLess(r["compact_bytes"], r["packed_bytes"])
                self.assertEqual(len(r["schedule"]), 12)

    def test_collapse(self):
        net = model()
        net.ffn.first[:, 0] = torch.tensor([1,4,1,4,1,4])
        saved = Compact(net.ffn)
        self.assertEqual(len(saved.stages), 4)
        self.assertEqual(saved.schedule.tolist(), [0,1,2,3,0,1,2,3,0,3,2,1])
        other = Compact(net.ffn)
        other._indices = ()
        other.load_state_dict(saved.state_dict())
        x = torch.randn(1,8,net.cfg.d)
        for layer in range(6):
            torch.testing.assert_close(other(x,layer), net.ffn.eval()(x,layer), rtol=0, atol=0)
