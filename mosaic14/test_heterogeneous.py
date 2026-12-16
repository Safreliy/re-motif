import unittest
import torch
from torch.nn import functional as F

if __package__:
    from .model import Config, Model
else:
    from model import Config, Model


def net(mode='mixed', aligned=False):
    torch.manual_seed(17)
    return Model(Config(vocab=64, d=16, heads=2, seq=8, hidden=48,
                        stage_skip=True, stage_scale='dense',
                        kind='hetero' if mode else 'hier',
                        options={'hetero_mode': mode, 'align_channels':aligned})).double()


class TestMixed(unittest.TestCase):
    def test_control(self):
        a, b = net(None), net('silu')
        ids = torch.randint(64, (2, 8))
        torch.testing.assert_close(a(ids), b(ids))
        for mode in ['mixed', 'reverse', 'balanced', 'gelu', 'silu']:
            m = net(mode)
            self.assertEqual(m.budget(), a.budget())
            self.assertEqual(m.graph()['routes'], a.graph()['routes'])
            self.assertEqual([r['calls'] for r in m.graph()['addresses']], [3]*8)

    def test_reference(self):
        m = net().ffn
        x = torch.randn(2, 8, 16, dtype=torch.double, requires_grad=True)
        up, down = m.bank.up, m.bank.down
        def primitive(i, z):
            start = (i//2)*24 + (8 if i%2 else 0)
            end = start + (16 if i%2 else 8)
            a, b = F.linear(z, up.view(-1,16)[2*start:2*end]).chunk(2,-1)
            w = down.transpose(0,1).reshape(16,-1)[:,start:end]
            return F.linear((F.silu(a) if i%2 else F.gelu(a, approximate='tanh'))*b, w)
        for j, (a,b,c,d) in enumerate(m.graph()['routes']):
            z = x + primitive(a,x) + primitive(b,x)
            z = F.rms_norm(z, (16,), eps=1e-6)
            ref = primitive(c,z) + primitive(d,z)
            y = m(x,j)
            torch.testing.assert_close(y, ref)
            for p, q in zip(*(torch.autograd.grad(t.sum(), (x,up,down)) for t in (ref,y))):
                torch.testing.assert_close(p,q)

    def test_probe(self):
        if __package__:
            from .b_probe import probe
        else:
            from b_probe import probe
        m = net()
        ids = torch.randint(64, (2, 8))
        base = m(ids).detach()
        graph = m.graph()
        def evaluate(model):
            return dict(n_tokens=16, nll_sum=float((model(ids)-base).square().sum()))
        rows = probe(m, evaluate)
        self.assertEqual(len(rows), 16)
        self.assertTrue(all(r['delta_nats'] > 0 for r in rows[1:-1]))
        self.assertEqual(rows[-1]['delta_nats'], 0)
        saved = m.ffn.bank.up.detach().clone()
        def fail(model):
            if not torch.equal(model.ffn.bank.up, saved):
                raise RuntimeError('interrupted')
            return evaluate(model)
        with self.assertRaisesRegex(RuntimeError, 'interrupted'):
            probe(m, fail)
        self.assertTrue(m.training)
        self.assertEqual(m.graph(), graph)
        torch.testing.assert_close(base, m(ids))

    def test_logical_swap(self):
        if __package__:
            from .b_probe import exchange
        else:
            from b_probe import exchange
        for mode in ('mixed','reverse','balanced'):
            b = net(mode).ffn.bank
            widths = b.widths * 4
            def read():
                up = b.up.flatten(0,1).detach().clone().split([2*w for w in widths])
                down = b.down.transpose(0,1).flatten(1).detach().clone().T.split(widths)
                return [(*a.chunk(2), d) for a,d in zip(up,down)]
            orig = read()
            for i in range(2):
                ids = [i, i+4, i+2, i+6]
                exchange(b, ids)
                for j, addr in enumerate(read()):
                    torch.testing.assert_close(addr, orig[j^4 if j in ids else j], atol=0, rtol=0)
                exchange(b, ids)
            exchange(b, list(range(8)), matched=True)
            n = min(widths)
            for j, addr in enumerate(read()):
                for k, part in enumerate(addr):
                    torch.testing.assert_close(part[:n], orig[j^1][k][:n], atol=0, rtol=0)
                    torch.testing.assert_close(part[n:], orig[j][k][n:], atol=0, rtol=0)

    def test_train_probe_summary(self):
        import json
        import os
        import subprocess
        import sys
        import tempfile
        from pathlib import Path
        import numpy as np
        if __package__:
            from .b_configs import config
            from .b_summary import summarize
        else:
            from b_configs import config
            from b_summary import summarize

        here = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rng = np.random.default_rng(173)
            (root/'data.json').write_text('{"vocab":64}')
            rng.integers(64,size=120,dtype='<u2').tofile(root/'train.bin')
            rng.integers(64,size=71,dtype='<u2').tofile(root/'dev.bin')
            np.array([0,11,48,71],dtype='<i8').tofile(root/'dev.idx')
            cfg = config(steps=3)
            cfg['model'] = dict(cfg['model'],d=16,hidden=48,seq=8,vocab=64,heads=2)
            cfg.update(batch=2, device='cpu')
            (root/'cfg.json').write_text(json.dumps(cfg))
            def execute(script,*args):
                subprocess.run([sys.executable,'-B',str(here/script),'--data',str(root),*args],
                               check=True,stdout=subprocess.DEVNULL,
                               env=dict(os.environ, OMP_NUM_THREADS='1'))
            out = root/'run'
            execute('train.py','--config',root/'cfg.json','--out',out)
            execute('b_probe.py','--ckpt',out/'last.pt','--out',root/'raw.json','--device','cpu')
            events = map(json.loads,(out/'metrics.jsonl').read_text().splitlines())
            dev = next(e for e in events if e['event']=='dev')
            raw = json.loads((root/'raw.json').read_text())
            self.assertEqual(raw['rows'][0]['nll_sum'],dev['nll_sum'])
            self.assertEqual(raw['rows'][-1]['nll_sum'],dev['nll_sum'])
            stats = summarize(raw)
            self.assertEqual(stats['n_tokens'],68)
            self.assertEqual(len(stats['contrasts']),4)
            raw['rows'][2]['docs'][0]['id'] = 999
            with self.assertRaisesRegex(ValueError,'unpaired'):
                summarize(raw)

    def test_aligned(self):
        baseline = net(None)
        ids = torch.randint(64, (2, 8))
        for mode in ('mixed', 'reverse'):
            m = net(mode, aligned=True)
            self.assertTrue(m.graph()['align_channels'])
            m.ffn.bank.gates = ('silu','silu')
            torch.testing.assert_close(m(ids), baseline(ids), atol=1e-12, rtol=1e-12)
            self.assertEqual(m.budget(), baseline.budget())

    def test_series(self):
        import numpy as np
        if __package__:
            from .b_series import estimate
        else:
            from b_series import estimate
        n = np.array([1,9])
        delta = np.tile(n*np.log(1.02),(6,1))
        for v in estimate(delta,n).values():
            np.testing.assert_allclose(v,2)
        with self.assertRaises(ValueError):
            estimate(delta[:-1],n)
        # Six different effects, each constant across documents.
        varied = np.arange(6)[:,None]*delta
        summary = estimate(varied,n)
        np.testing.assert_allclose(summary['document_ci95_pct'],summary['mean_pct'])
        self.assertLess(summary['seed_ci95_pct'][0],summary['mean_pct'])
