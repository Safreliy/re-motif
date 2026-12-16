import unittest
import copy
from types import SimpleNamespace

import torch

if __package__:
    from .evolution import Evolution, select
    from .lineage import summarize
    from .probe_evolution import probe
else:
    from evolution import Evolution, select
    from lineage import summarize
    from probe_evolution import probe


class EvolutionTests(unittest.TestCase):
    def test_resume_inside_probe(self):
        if __package__:
            from .model import Config, Model
        else:
            from model import Config, Model
        cfg = Config(kind="shared", d=16, hidden=32, vocab=32, seq=8)

        def create():
            model = Model(cfg)
            return model, Evolution(model, 30, 21, random=True), torch.optim.AdamW(model.parameters())

        def train(bundle, steps):
            model, evo, opt = bundle
            events = []
            for i in steps:
                opt.zero_grad()
                evo.before_step(i)
                logits = model(torch.arange(8).view(1, 8))
                logits.square().mean().backward()
                opt.step()
                events.extend(evo.after_step(i, opt))
            return events

        torch.manual_seed(19)
        original = create()
        train(original, range(1, 8))
        restored = create()
        for obj, source in zip(restored, original):
            obj.load_state_dict(copy.deepcopy(source.state_dict()))
        self.assertEqual(train(original, range(8, 20)), train(restored, range(8, 20)))
        for a, b in zip(original[0].parameters(), restored[0].parameters()):
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_conflict(self):
        g = torch.tensor([[1., 0], [-1., 0], [0., 1], [0., 1]])
        gram = (g @ g.T).repeat(3, 1, 1)
        gram[1, 0, 1] = 1
        args = ([0, 0, 1, 1], 4, gram, [1, 1, 0, 0], None)
        self.assertEqual(select("split", *args)[:3], (0, 2, [1]))
        self.assertEqual(select("prune", *args)[:3], (1, 0, [2, 3]))

    def run_graph(self, random):
        torch.manual_seed(3)
        up, down = [torch.nn.Parameter(torch.randn(8, 3, 3)) for _ in range(2)]
        ffn = SimpleNamespace(routes=torch.arange(24).view(6, 4)%8,
                              bank=SimpleNamespace(up=up, down=down))
        evo = Evolution(SimpleNamespace(ffn=ffn), 30, 123, random)
        opt = torch.optim.AdamW([up, down])
        history = []
        config = dict(seed=123, steps=30, model=dict(blocks=8), evolution=dict(random=random))
        rows = [dict(event="start", step=0, routes=ffn.routes.tolist(), config=config,
                     data_sha256="synthetic")]
        for step in range(1, 31):
            opt.zero_grad()
            evo.before_step(step)
            outputs = []
            for layer, ids in enumerate(ffn.routes):
                w = down[ids]
                if ffn.probe:
                    ffn.probe(layer, w)
                outputs.append(w @ torch.tanh(up[ids]))
            (torch.stack(outputs)*torch.randn(6, 4, 3, 3)).sum().backward()
            opt.step()
            tensors = [t for p in (up, down) for t in
                       (p, opt.state[p]["exp_avg"], opt.state[p]["exp_avg_sq"])]
            prior = [t.detach().clone() for t in tensors]
            for e in evo.after_step(step, opt):
                rows.append(dict(event="evolution", step=step, events=[e], routes=ffn.routes.tolist()))
                a, b = e["src"], e["dst"]
                history.append((e["op"], e["active"]))
                for t, old in zip(tensors, prior):
                    if e["op"] == "split":
                        torch.testing.assert_close(t[e["after"]], old[e["before"]])
                    else:
                        torch.testing.assert_close(t[a], torch.zeros_like(t[a]))
                        torch.testing.assert_close(t[b], old[b].lerp(old[a], e["source_fraction"]))
        result = summarize(rows)
        self.assertEqual(len(set(result["final_ids"].values())), 8)
        original = ffn.routes.clone()
        model = SimpleNamespace(ffn=ffn)

        def fake_loss(m):
            n = int((m.ffn.routes != original).sum())
            return dict(nll_sum=24+n, n_tokens=24)

        pairs = probe(model, result, fake_loss)["surviving_pairs"]
        self.assertTrue(pairs)
        for pair in pairs:
            self.assertAlmostEqual(pair["swap"]["delta_nll"], pair["parent_only"]["delta_nll"]
                                   + pair["clone_only"]["delta_nll"])
        self.assertTrue(torch.equal(ffn.routes, original))

        def fail_on_change(m):
            if not torch.equal(m.ffn.routes, original):
                raise RuntimeError("interrupted")
            return fake_loss(m)

        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            probe(model, result, fail_on_change)
        self.assertTrue(torch.equal(ffn.routes, original))
        replay = dict(rows[0], event="resume", step=4, routes=rows[1]["routes"])
        self.assertEqual(summarize(rows[:4]+[replay]+rows[2:]), result)
        bad = copy.deepcopy(rows)
        bad[2]["events"][0]["norms_after"]["down.exp_avg"][1] += 1
        with self.assertRaisesRegex(ValueError, "clone mismatch"):
            summarize(bad)
        bad = copy.deepcopy(rows)
        bad[3]["routes"][0][0] = -1
        with self.assertRaisesRegex(ValueError, "graph mismatch"):
            summarize(bad)
        return history

    def test_matched_schedule(self):
        ops = "split split merge split prune split".split()
        for random in (False, True):
            self.assertEqual(self.run_graph(random), list(zip(ops, [7, 8, 7, 8, 7, 8])))


if __name__ == "__main__":
    unittest.main()
