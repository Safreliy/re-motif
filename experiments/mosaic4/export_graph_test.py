import unittest
import numpy as np
from export_graph import expand, profile


class TestTrace(unittest.TestCase):
    def setUp(self):
        self.w = np.ones((4,3), np.float32)
        self.lib = [
            dict(n=2, act=["relu", "id"], addr=[0,1], gen=0),
            dict(n=1, act=["relu"], addr=[2], gen=0),
            dict(n=2, nodes=[[0,[0,1]], [1,[2]], [0,[4,3]]], out=[5,6], gen=1),
            dict(n=2, nodes=[[2,[0,1]], [2,[2,3]]], out=[4,5,3], gen=2),
        ]
        self.graph = dict(n=48, nodes=[[3,[2*i,2*i+1]] for i in range(24)],
                          out=[48+3*i for i in range(24)])

    def test_fanout(self):
        t = expand(self.lib, self.graph, self.w)
        self.assertEqual(t["outputs"][:2], [56,66])
        self.assertEqual(t["calls"][0]["outputs"], [56,57,52])
        self.assertEqual(t["rows"][8]["inputs"], [55,54])
        self.assertEqual(t["calls"][4]["path"], [0,0,2])
        self.assertEqual(t["rows"][0]["addr"], t["rows"][3]["addr"])
        self.assertEqual(t["rows"][0]["path"], t["rows"][1]["path"])
        info = profile(t, np.zeros((97,5)))
        self.assertEqual(info["depth"], 6)
        self.assertEqual(info["types"], {0:96,1:48,2:48,3:24})
        self.assertEqual(info["mac"], 64*24*18 + 480)
        self.assertEqual(info["live_mac"], info["mac"]-64*24*2)

    def test_invalid(self):
        for attr, value in [("out", [48]), ("nodes", [[0,[48,2]]])]:
            self.assertRaises(ValueError, expand, self.lib, dict(self.graph, **{attr:value}), self.w)
        self.lib[2]["nodes"][0][0] = 3
        self.assertRaises(ValueError, expand, self.lib, self.graph, self.w)


if __name__ == '__main__':
    unittest.main()
