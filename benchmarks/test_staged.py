"""Verify external placement novelty and the frozen paired run plan."""

from collections import Counter
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from .models import accounting
from .run_omniglot import run
from .stage_omniglot import commands
from .staged import graph_invariants, make_staged_model, manifest, staged_placement


class StagedOmniglotTests(unittest.TestCase):
    def test_canonical_endpoint_paths_and_budget_match(self):
        families = manifest()["placement_families"]
        expected = {"train": (1, 1, 4, 4), "valid": (1, 2, 3, 4), "test": (2, 2, 2, 4)}
        models = {v: make_staged_model(v, 196, 5)
                  for v in ("coherent", "independent", "closed", "untied", "compact")}
        for split, family in families.items():
            for graph_id in family["ids"]:
                model_counts = {}
                for variant, model in models.items():
                    graph = staged_placement(graph_id, closed=variant == "closed")
                    invariants = graph_invariants(graph)
                    self.assertEqual(invariants["identity"], expected[split])
                    self.assertEqual(invariants["active_occurrences"], 10)
                    self.assertEqual(invariants["endpoint_depth"], 12)
                    self.assertEqual(invariants["readout_count"], 4)
                    self.assertEqual(invariants["internal_routes"], 6 if variant == "closed" else 10)
                    model_counts[variant] = accounting(model, graph)
                    if variant == "independent":
                        types = Counter(occ.type_id for occ in graph.occurrences)
                        for phase in range(3):
                            self.assertEqual(types, Counter(o.phase_types[phase] for o in graph.occurrences))
                        self.assertTrue(all(len(set(o.phase_types)) > 1 for o in graph.occurrences))
                self.assertEqual({v["adaptation"] for v in model_counts.values()}, {5632})
                self.assertEqual(model_counts["coherent"]["prior_total"], 10217)
                self.assertEqual(model_counts["closed"]["prior_total"], 10217)
                self.assertEqual(model_counts["independent"]["prior_total"], 10217)
                self.assertEqual(model_counts["compact"]["prior_total"], 10138)

    def test_complete_cpu_validation_plan(self):
        plan = tuple(commands("data", "output"))
        self.assertEqual(len(plan), 35)
        self.assertEqual({c[c.index("--device") + 1] for c in plan}, {"cpu"})
        self.assertEqual({c[c.index("--split") + 1] for c in plan}, {"valid"})
        self.assertEqual({c[c.index("--seed") + 1] for c in plan}, {"201", "202", "203", "204", "205"})

    def test_gated_test_plan_uses_the_paired_checkpoint(self):
        with self.assertRaises(ValueError):
            tuple(commands("data", "output", checkpoint_root="checkpoints"))
        for command in commands("data", "output", checkpoint_root="checkpoints", gate_file="gate.json"):
            variant = command[command.index("--variant") + 1]
            seed = command[command.index("--seed") + 1]
            self.assertEqual(command[command.index("--split") + 1], "test")
            self.assertEqual(command[command.index("--checkpoint") + 1],
                             str(Path("checkpoints") / f"{variant}-{seed}" / "checkpoint.pt"))

    def test_missing_authorization_never_reads_test(self):
        with tempfile.TemporaryDirectory() as directory, patch("benchmarks.run_omniglot.load_omniglot") as load:
            args = SimpleNamespace(**manifest()["configuration"], design="staged", variant="coherent", seed=201,
                                   split="test", gate_file=None, checkpoint=None, data=directory,
                                   output=str(Path(directory) / "uncreated"))
            with self.assertRaisesRegex(ValueError, "gate authorization"):
                run(args)
            load.assert_not_called()
            self.assertFalse(Path(args.output).exists())


if __name__ == "__main__":
    unittest.main()
