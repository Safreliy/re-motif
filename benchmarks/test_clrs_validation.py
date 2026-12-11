"""Check CLRS CPU validation split guards and architecture matching."""

from unittest import TestCase
from unittest.mock import patch

import torch

from .clrs import NodeProcessor
from .run_clrs_validation import config, load_sources
from .staged import staged_placement
from .summarize_clrs import paired_interval


class CLRSValidationTests(TestCase):
    def test_validation_loader_never_passes_held_out_algorithm_or_split(self):
        fixture = [(torch.zeros(3, 16, 4), torch.zeros(3, 16))]
        with patch("benchmarks.run_clrs_validation.official_batches", return_value=fixture) as load:
            for split in ("train", "val"):
                self.assertEqual(set(load_sources("data", split)), {"minimum", "quickselect"})
            with self.assertRaises(ValueError):
                load_sources("data", "test")
            self.assertEqual([call.args[1:3] for call in load.call_args_list],
                             [("minimum", "train"), ("quickselect", "train"),
                              ("minimum", "val"), ("quickselect", "val")])

    def test_all_staged_processors_match_active_boundary_budget(self):
        settings = config()
        counts = {}
        for variant in settings["variants"]:
            graph = staged_placement(121, closed=variant == "closed")
            model = NodeProcessor(variant, iterations=settings["iterations"], staged=True)
            counts[variant] = model.accounting(graph, 16)
        self.assertEqual({counts[v]["adaptation"] for v in counts}, {5632})
        self.assertEqual(counts["coherent"]["prior_total"], counts["closed"]["prior_total"])
        self.assertEqual(counts["coherent"]["prior_total"], counts["independent"]["prior_total"])
        self.assertLess(abs(counts["compact"]["prior_total"] / counts["coherent"]["prior_total"] - 1), 0.01)

    def test_bootstrap_preserves_constant_paired_difference(self):
        import numpy as np

        base = np.arange(20).reshape(5, 4)
        self.assertEqual(paired_interval(base - 2, base, draws=100), [-2, -2])
