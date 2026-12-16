import unittest
import torch

if __package__:
    from .model import Model, Config
else:
    from model import Model, Config


def model(mode="slow", norm="rms"):
    torch.manual_seed(223)
    return Model(Config(kind="adaptive", d=32, heads=2, vocab=128, hidden=96, seq=16,
                        stage_skip=True, stage_norm=norm, stage_scale="dense",
                        options=dict(mode=mode, warmup=2, interval=2, freeze=6)))


class Routing(unittest.TestCase):
    def test_schedule(self):
        net = model()
        ids = torch.randint(128, (2, 16))
        f = net.ffn
        original = f.first.clone()
        for _ in range(2):
            net(ids).sum().backward()
        torch.testing.assert_close(original, f.first)
        self.assertGreater(f.score.min().item(), 0)
        f.score.copy_(f.routes[:, :2].ne(original))
        restored = model()
        restored.load_state_dict(net.state_dict())
        for _ in range(2):
            torch.testing.assert_close(restored(ids), net(ids))
        self.assertTrue((f.first != original).all())
        self.assertEqual(restored.graph(), net.graph())
        f.score.fill_(1.)
        f.score.add_(.01*f.routes[:, :2].eq(original))
        net(ids)
        self.assertTrue((f.first != original).all())
        f.score.copy_(f.routes[:, :2].eq(original))
        for _ in range(4):
            net(ids)
        self.assertEqual(net.graph()["switches"], [1]*6)
        self.assertEqual(sum(net.graph()["train_calls"]), 18*9)

    def test_replay(self):
        reference = model("fixed")
        cfg = reference.cfg
        cfg.options["replay223"] = True
        torch.manual_seed(223)
        replay = Model(cfg)
        for a,b in zip(reference.parameters(), replay.parameters()):
            torch.testing.assert_close(a,b, atol=0, rtol=0)
        self.assertEqual(replay.graph()["live_calls"], reference.graph()["live_calls"])
        self.assertEqual(replay.ffn.first.flatten().tolist(), [0,4,0,4,1,5])
        self.assertEqual(len(set(map(tuple, replay.graph()["routes"]))), 4)

    def test_balanced(self):
        net = model("balanced")
        f = net.ffn
        counts = f.graph()["live_calls"]
        original = f.first.clone()
        f.score.fill_(1.)
        f.score[4:, 1] = 1.01
        f._choose()
        torch.testing.assert_close(f.first, original)
        f.score[4:, 1] = 1.2
        f._choose()
        self.assertEqual(f.first.flatten().tolist(), [0, 4, 0, 4, 1, 5])
        for _ in range(10):
            net(torch.randint(128, (2, 16))).sum().backward()
            self.assertEqual(f.graph()["live_calls"], counts)
        self.assertEqual(f.graph()["train_calls"], [n*10 for n in counts])

    def test_pack_and_calls(self):
        for mode, norm in (("slow","rms"), ("fixed","rms"), ("slow","layer"), ("fixed","layer")):
            net = model(mode, norm)
            self.assertEqual(net.graph()["stage_norm"], norm)
            ids = torch.randint(128, (2,16))
            for _ in range(5):
                net(ids)
            f = net.eval().ffn
            calls = []
            f.bank.register_forward_pre_hook(lambda _, args: calls.append(args[1].tolist()))
            before = f.graph()
            y = net(ids)
            self.assertEqual(before, f.graph())
            self.assertEqual([len(c) for c in calls], [1, 2]*6)
            self.assertEqual(f.active_weights(), 3*32*24*18)
            if mode == "fixed":
                self.assertEqual(before["unused"], 0)
                self.assertEqual(before["switches"], [0]*6)
            net.ffn = f.pack()
            self.assertEqual(sum(b.numel() for b in net.ffn.buffers()), f.active_weights())
            torch.testing.assert_close(net(ids), y, rtol=0, atol=0)
