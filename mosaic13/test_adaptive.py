import random
import unittest
from copy import deepcopy
from types import SimpleNamespace

import torch

if __package__:
    from .adaptive import controls, decide
    from .evolution import Evolution, select
    from .lineage import summarize
else:
    from adaptive import controls, decide
    from evolution import Evolution, select
    from lineage import summarize


class AdaptiveTests(unittest.TestCase):
    def test_thresholds(self):
        ids = [0,1,0,1,2,3,2,3]
        windows = torch.zeros(3,8,8, dtype=torch.double)
        def decide_for(op, k=6):
            return decide(op, ids, k, 2, windows.tolist(), [1.]*8)

        windows[:,0,2] = torch.tensor([-.05,-.05,.001])
        self.assertEqual(decide_for("split")[1]["reason"], "no_persistent_conflict")
        windows[2,0,2] = -.001
        self.assertEqual(decide_for("split")[0], (0,4,[2]))
        self.assertEqual(decide_for("merge", 5)[1]["reason"], "no_compatible_target")
        windows.fill_(.02)
        windows[:,0,1] = .99  # shared layer: excluded despite high score
        self.assertEqual(decide_for("merge", 5)[0], (0,2,[0,2]))
        self.assertEqual(decide_for("prune", 5)[1]["reason"], "not_low_utility")
        with self.assertRaisesRegex(RuntimeError, "unmatched replay"):
            select("merge", [0,1,2,3], 4, torch.ones(3,4,4), [1]*4, random.Random(5), 4)

    def test_replay(self):
        def run(treatment):
            torch.manual_seed(17)
            bank = SimpleNamespace(up=torch.nn.Parameter(torch.randn(8,3,3)),
                                   down=torch.nn.Parameter(torch.randn(8,3,3)))
            ffn = SimpleNamespace(bank=bank, routes=torch.arange(24).view(6,4)%8)
            evo = Evolution(SimpleNamespace(ffn=ffn), 230, 17, **treatment)
            opt = torch.optim.AdamW([bank.up, bank.down])
            cfg = dict(steps=230, seed=17, model=dict(blocks=8), evolution=treatment)
            rows = [dict(event="start", config=cfg, routes=ffn.routes.tolist())]
            for step in range(1, 139):
                evo.before_step(step)
                if not ffn.probe:
                    continue
                opt.zero_grad()
                loss = bank.up.square().sum()
                for layer, ids in enumerate(ffn.routes):
                    w = bank.down[ids]
                    ffn.probe(layer,w)
                    # First two probes split, next uses compatible gradients for merge.
                    g = torch.ones_like(w)
                    if step <= 46 or step >= 116:
                        if layer == 0:
                            g.neg_()
                    loss = loss + (w*g).sum()
                loss.backward()
                opt.step()
                events = evo.after_step(step,opt)
                if events:
                    rows.append(dict(event="evolution", events=events, step=step,
                                     routes=ffn.routes.tolist()))
            rows.append(dict(event="end", step=230, routes=ffn.routes.tolist()))
            return rows
        actual = run(dict(adaptive=True))
        replay, fixed = controls(actual)
        counter = run(replay["evolution"])
        def operations(rows):
            return [(e["step"],e["op"],e["active"],e["duplicate_calls"])
                    for e in summarize(rows)["events"]]
        ops = operations(actual)
        self.assertEqual(ops, operations(counter))
        self.assertEqual([s[1] for s in ops[:4]], ["split","split","merge","skip"])
        self.assertEqual(fixed["model"]["blocks"], ops[-1][2])
        self.assertFalse(any(o[3] for o in ops))
        bad = deepcopy(actual)
        bad[4]["events"][0]["reason"] = "minimum_bank"
        with self.assertRaisesRegex(ValueError, "skip decision"):
            summarize(bad)
        bad = deepcopy(actual)
        bad[1]["events"][0]["scores"].pop()
        with self.assertRaisesRegex(ValueError, "missing adaptive candidate"):
            summarize(bad)
        bad = deepcopy(counter)
        bad[1]["events"][0]["anchors"].reverse()
        with self.assertRaisesRegex(ValueError, "random split choice"):
            summarize(bad)


if __name__ == "__main__":
    unittest.main()
