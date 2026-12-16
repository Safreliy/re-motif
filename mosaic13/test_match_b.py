import json
import random
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

if __package__:
    from .evolution import Evolution
    from .match_b import SEEDS, START, simulate
else:
    from evolution import Evolution
    from match_b import SEEDS, START, simulate


def trajectory(cls, seed, **options):
    torch.manual_seed(seed)
    w = [torch.nn.Parameter(torch.randn(8, 3, 3)) for _ in range(2)]
    ffn = SimpleNamespace(routes=torch.zeros((6,4), dtype=torch.long),
                          bank=SimpleNamespace(up=w[0],down=w[1]))
    before = torch.get_rng_state()
    evo = cls(SimpleNamespace(ffn=ffn),4096,seed,**options)
    if not torch.equal(before, torch.get_rng_state()):
        raise AssertionError("operation seed affected torch RNG")
    if ffn.routes.flatten().tolist() != START:
        raise AssertionError("unexpected initial graph")
    opt = torch.optim.AdamW(w)
    events = []
    for event in evo.schedule:
        for offset in evo.offsets:
            for step in range(event-offset-2,event-offset+1):
                evo.before_step(step)
                opt.zero_grad()
                loss = w[0].square().sum()
                for layer, ids in enumerate(ffn.routes):
                    down = w[1][ids]
                    ffn.probe(layer,down)
                    loss = loss + (down*torch.randn_like(down)).sum()
                loss.backward()
                opt.step()
                events.extend(evo.after_step(step,opt))
    return events, [p.detach().tolist() for p in w], torch.get_rng_state().tolist()


class ConditionalTests(unittest.TestCase):
    def test_all_decisions(self):
        plan = json.loads(Path(__file__).with_name("matched_b.json").read_text())
        self.assertEqual([p["seed"] for p in plan], SEEDS)
        for p in plan:
            s, chosen = p["seed"], p["operation_seed"]
            self.assertTrue(all(simulate(s,i) is None for i in range(10000*s,chosen)))
            self.assertEqual(json.loads(json.dumps(simulate(s,chosen))),p["history"])
            events, _, state = trajectory(Evolution,s,random=True,operation_seed=chosen)
            self.assertEqual([e["step"] for e in events],[409,819,1228,1638,2048,2457])
            self.assertEqual([[e[k] for k in ("src","dst","moved","after")] for e in events],
                             p["history"])
            self.assertEqual(state, trajectory(Evolution,s,random=True)[2])

    def test_default(self):
        before = random.getstate()
        self.assertEqual(trajectory(Evolution,17,random=True),
                         trajectory(Evolution,17,random=True,operation_seed=17))
        self.assertEqual(before,random.getstate())
        with self.assertRaises(ValueError):
            trajectory(Evolution,17,operation_seed=0)
        with self.assertRaises(ValueError):
            trajectory(Evolution,17,random=True,adaptive=True,operation_seed=0)


if __name__ == "__main__":
    unittest.main()
