import json
from pathlib import Path
import unittest

from .graph import audit, signals, usage


class GraphTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1]
        self.graph = json.loads((root / "report_tiles/example.json").read_text())["graph"]

    def test_example(self):
        audit(self.graph)
        a, b = usage("example", self.graph)
        self.assertEqual(a["level_and_lanes"], "1:1-2 1:3-4 1:5-6 3:5-6")
        self.assertEqual(b["parameters"], 840)

    def test_wrong_producer(self):
        self.graph["placements"][3]["inputs"][1] = 1
        with self.assertRaises(ValueError):
            audit(self.graph)

    def test_budget(self):
        self.graph["types"][0]["parameters"] *= 4
        with self.assertRaises(ValueError):
            audit(self.graph)

    def test_overlap(self):
        self.graph["placements"][1]["lane"] -= 1
        with self.assertRaises(ValueError):
            audit(self.graph)

    def test_missing_signal(self):
        with self.assertRaises(ValueError):
            signals(self.graph, [])
