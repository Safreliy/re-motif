import unittest
from collections import Counter

if __package__:
    from .extract_motifs import extract, expand, propose, attach_dev, selection_only
    from .hierarchy import build_graph
    from .model import Config, Model
else:
    from extract_motifs import extract, expand, propose, attach_dev, selection_only
    from hierarchy import build_graph
    from model import Config, Model


class DiscoveryTest(unittest.TestCase):
    def test_permuted_duplicates(self):
        rows = [[1,0,1,2,3,4],[1,1,0,4,3,2],[2,3,4,1,0,1]]
        graph = extract(rows,2)
        self.assertEqual(expand(graph), rows)
        self.assertEqual(graph["repeated_chains"], [0])
        self.assertEqual(graph["chains"][0]["layers"], [0,1])
        self.assertIn([1,1], [p["blocks"] for p in graph["repeated_pairs"]])
        self.assertEqual(len(graph["parallel"]),2)
        with self.assertRaises(ValueError):
            extract(rows,4)

    def test_actual_flat_candidates(self):
        rows = build_graph(6,4,8,True)
        graph = extract(rows,2)
        self.assertFalse(graph["repeated_chains"])
        self.assertEqual(len(graph["repeated_pairs"]),4)
        source = dict(stages=2,routes=rows)
        result = dict(kind="flat", seed=17, step=4096, data_sha256="test",
                      source_graph=source, extracted=graph)
        cases = []
        for i in range(7):
            cases.append(dict(op="base" if not i else "drop", layers=[i-1] if i else [],
                              docs=[dict(id=k, n_tokens=10, nll_sum=30+i) for k in range(8)]
                                   + [dict(id=8, n_tokens=1000, nll_sum=10000-100*i)], nll_sum=30+i,
                              n_tokens=10, routes=rows, delta_nats=i/10))
        probe = dict(split="dev", graph=source, step=4096, seed=17, data_sha256="test",
                     rows=cases, checkpoint_sha256="test")
        with self.assertRaises(ValueError):
            attach_dev(result,probe)
        probe = selection_only(probe)
        attach_dev(result,probe)
        plan = propose(result)
        self.assertEqual(plan["candidates"], [(1,2,5),(2,1,3)])
        self.assertEqual(plan["source"],2)
        self.assertEqual(result["dev"]["tokens"],80)
        self.assertEqual(result["dev"]["sensitivity"][0]["positive_documents"],8)
        self.assertEqual(result["dev"]["sensitivity"][0]["leave_one_out_nats"],[.1]*8)
        result["dev"]["drop_nats"][1] = result["dev"]["drop_nats"][2]
        self.assertEqual(propose(result)["source"],1)
        proposed = plan["model_patch"]["motif_routes"]
        self.assertEqual(proposed[1],proposed[2])
        self.assertEqual(expand(plan["graph"]),proposed)
        self.assertEqual(list(map(Counter,zip(*rows))),list(map(Counter,zip(*proposed))))
        model = Model(Config(**plan["model_patch"]))
        self.assertEqual(model.graph()["routes"],proposed)
        self.assertEqual(model.budget(),Model(Config(kind="flat")).budget())
        probe["split"] = "test"
        with self.assertRaises(ValueError):
            attach_dev(result,probe)
        proposed[0][0] = 99
        with self.assertRaises(ValueError):
            Model(Config(**plan["model_patch"]))


if __name__ == "__main__":
    unittest.main()
