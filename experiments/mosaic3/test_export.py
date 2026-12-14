"""Codec properties, adversarial shapes and static scalar paths. No datasets needed."""
from itertools import product
import unittest
import numpy as np
if __package__:
    from .export import count, fixed_head, pack, unpack, compile_graph, predict, image_input
else:
    from export import count, fixed_head, pack, unpack, compile_graph, predict, image_input


def fixture(w=64, l=3, c=5, k=19, m=29, hier=True, free=False, route="learned", train=True):
    g = np.random.default_rng(1001)
    return dict(W=w, L=l, C=c, K=k, M=m, hier=hier, free=free, route=route, train_head=train,
                head=g.normal(size=(w, c)) if train else fixed_head(w, c),
                bias=g.normal(size=c) if train else np.zeros(c),
                routes=g.integers(4, size=(l, w)) if route!="fixed" else np.zeros((l, w), int),
                bank=g.normal(size=(k, 2)), defs=g.integers(k, size=(m, 2, 2)),
                weights=g.normal(size=(l, w, 2, 2, 2)),
                indices=g.integers(m, size=(l, w)) if hier else g.integers(k, size=(l, w, 2, 2)))


class Codec(unittest.TestCase):
    def test_roundtrip(self):
        for (hier, free), route, train, w in product([(1,0), (0,0), (0,1)],
                                                    ["fixed","learned","random"], [0,1], [20,64]):
            d = fixture(hier=hier, free=free, route=route, train=train, w=w)
            models = [d, dict(d, class_ids=[2,4,6,8,10])]
            payload = pack(models)
            self.assertEqual(len(payload)*8, count(d, 2)["total"])
            decoded = unpack(payload)
            self.assertEqual(pack(decoded), payload)
            x = np.arange(2*w).reshape(2,w)/w
            np.testing.assert_array_equal(predict(compile_graph(decoded[1]), x), predict(compile_graph(d), x))

    def test_rejections(self):
        d = fixture()
        b = pack([d])
        for bad in (b[:-1], b+b'!', b'XXXX'+b[4:]):
            with self.assertRaises(ValueError):
                unpack(bad)
        with self.assertRaises(ValueError):
            pack([d, dict(d, bank=d["bank"]+1)])
        d["indices"][0,0] = d["M"]
        with self.assertRaises(ValueError):
            pack([d])

    def test_price(self):
        flat = fixture(l=4, k=16, hier=False, route="fixed")
        for t, l, k, m in [(1, 8, 16, 32), (1, 4, 16, 112), (4, 7, 64, 32), (4, 5, 16, 224)]:
            h = fixture(l=l, k=k, m=m)
            self.assertEqual(len(pack([flat]*t)), len(pack([h]*t)))

    def test_final_budgets(self):
        cases=[
            (1,3265,[(8,49,2),(8,33,2),(8,18,483),(8,17,435)]),
            (16,39472,[(9,16,2),(8,16,2),(15,19,451),(14,19,195)])]
        for tasks,expected,group in cases:
            for n,(l,k,m) in enumerate(group):
                d=fixture(l=l,k=k,m=m,hier=n>=2,route="learned" if n%2 else "fixed")
                self.assertEqual(len(pack([d]*tasks)),expected)

    def test_geometry(self):
        d = fixture(l=1)
        d["bank"][:] = 0
        d["bank"][0] = [1, 0]
        d["bank"][1] = [0, 1]
        d["defs"][:] = [[0,1],[0,1]]
        d["routes"][:] = 2
        x = np.eye(d["W"])
        trace = []
        predict(compile_graph(d), x, trace)
        parts = np.tanh(x)/np.sqrt(2)
        expected = np.tanh(parts + np.roll(parts, -16, 1))
        np.testing.assert_allclose(trace[0]["out"], expected, atol=1e-7)

    def test_pool(self):
        x = np.zeros((2,1,28,28), np.uint8)
        x[0,0,3,3] = 255
        out = image_input(x, 64)
        self.assertEqual(list(np.where(out[0] != -1)[0]), [0,1,8,9])
        self.assertEqual(out[0,0], -.875)


if __name__ == "__main__":
    unittest.main()
