"""Mathematical invariants of the subgraph architecture."""

from dataclasses import replace
import unittest

import torch
from torch.func import functional_call

from nsgraph.model import ENCODER, ModelConfig, Occurrence, Placement, SubgraphLibrary


class SubgraphInvariants(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(325)
        self.config = ModelConfig(
            3, 2, num_types=2, num_occurrences=3, q=3, m=4, p=2, max_fanin=2,
        )
        self.placement = Placement(
            (Occurrence(0, 0, 0), Occurrence(0, 1, 1), Occurrence(1, 1, 2)),
            {
                (0, 0): (ENCODER,),
                (1, 0): ((0, 0), ENCODER),
                (2, 0): (ENCODER,),
                (0, 2): ((1, 0),),
                (1, 2): ((0, 2), (2, 1)),
            },
            ((1, 2),),
        )
        self.model = SubgraphLibrary(self.config).double()
        self.x = torch.randn(5, 3, dtype=torch.float64)

    def test_explicit_untied_forward_and_summed_gradients(self):
        untied = SubgraphLibrary(replace(self.config, sharing="untied")).double()
        with torch.no_grad():
            for r, occurrence in enumerate(self.placement.occurrences):
                untied.core[r].load_state_dict(self.model.core[occurrence.type_id].state_dict())
            untied.prior.load_state_dict(self.model.prior.state_dict())
            untied.encoder.load_state_dict(self.model.encoder.state_dict())
            untied.head.load_state_dict(self.model.head.state_dict())

        tied_y = self.model(self.x, self.placement)
        expanded_y = untied(self.x, self.placement)
        torch.testing.assert_close(tied_y, expanded_y, atol=0, rtol=0)
        tied_y.square().sum().backward()
        expanded_y.square().sum().backward()
        for bank_id, bank in enumerate(self.model.core):
            matching = [
                dict(untied.core[r].named_parameters())
                for r, occurrence in enumerate(self.placement.occurrences)
                if occurrence.type_id == bank_id
            ]
            for name, parameter in bank.named_parameters():
                summed = sum(
                    weights[name].grad if weights[name].grad is not None
                    else torch.zeros_like(weights[name])
                    for weights in matching
                )
                actual = parameter.grad if parameter.grad is not None else torch.zeros_like(parameter)
                torch.testing.assert_close(actual, summed, atol=1e-14, rtol=1e-13)

    def test_port_forward_matches_materialized_edge_matrices(self):
        gamma = self.model.initial_boundary(self.placement)
        # Nonuniform routing verifies aggregation in the message space.
        gamma["A.1.0"] = torch.tensor([0.4, -0.2], dtype=self.x.dtype)
        encoded = self.model.encoder(self.x)
        states = {}
        order = sorted(
            [(r, t) for r in range(3) for t in range(3)],
            key=lambda node: self.placement.occurrences[node[0]].start + node[1],
        )
        for r, t in order:
            stage = self.model.core[self.placement.occurrences[r].type_id][t]
            pre = stage["bias"].expand(self.x.size(0), -1)
            if t:
                pre = pre + states[r, t - 1] @ stage["weight"].T
            sources = self.placement.incoming.get((r, t), ())
            if sources:
                import_matrix = gamma[f"U.{r}.{t}"]
                weights = gamma[f"A.{r}.{t}"].softmax(0) if len(sources) > 1 else [1.0]
                for source, alpha in zip(sources, weights):
                    if source == ENCODER:
                        pre = pre + alpha * (encoded @ import_matrix.T)
                    else:
                        export_matrix = gamma[f"V.{source[0]}.{source[1]}"]
                        edge_matrix = import_matrix @ export_matrix
                        pre = pre + alpha * (states[source] @ edge_matrix.T)
            states[r, t] = torch.nn.functional.silu(pre)
        head_matrix = self.model.head.weight @ gamma["V.1.2"]
        expected = states[1, 2] @ head_matrix.T + self.model.head.bias
        torch.testing.assert_close(self.model(self.x, self.placement, gamma), expected)

    def test_topology_rejects_backward_same_level_duplicate_and_overlap(self):
        for destinations, occurrences in (
            ({(0, 0): ((1, 2),)}, self.placement.occurrences),
            ({(1, 0): ((2, 0),)}, self.placement.occurrences),
            ({(1, 0): ((0, 0), (0, 0))}, self.placement.occurrences),
            ({}, (Occurrence(0, 0, 0), Occurrence(0, 1, 0), Occurrence(1, 1, 2))),
        ):
            with self.subTest(destinations=destinations, occurrences=occurrences):
                malformed = replace(
                    self.placement, occurrences=occurrences,
                    incoming=self.placement.incoming | destinations,
                )
                with self.assertRaises(ValueError):
                    self.model.validate_placement(malformed)

    def test_type_intervention_targets_all_its_occurrences(self):
        boundary = self.model.initial_boundary(self.placement)
        before, states = self.model(self.x, self.placement, boundary, return_states=True)
        parameters = dict(self.model.named_parameters())
        snapshot = {name: p.detach().clone() for name, p in parameters.items()}
        boundary_snapshot = {name: p.detach().clone() for name, p in boundary.items()}
        replacements = {
            name: parameters[name] + 1 for name in self.model.core_parameter_names(0)
        }
        after, changed_states = functional_call(
            self.model, replacements, (self.x, self.placement, boundary),
            {"return_states": True},
        )
        self.assertFalse(torch.equal(before, after))
        expected = {(r, phase) for r in (0, 1) for phase in range(self.config.q)}
        self.assertEqual(set(self.model.core_occurrences(self.placement, 0)), expected)
        self.assertEqual({n for n in states if not torch.equal(states[n], changed_states[n])}, expected)
        for name, original in snapshot.items():
            self.assertTrue(torch.equal(original, parameters[name]))
        for name, original in boundary_snapshot.items():
            self.assertTrue(torch.equal(original, boundary[name]))

    def test_independent_stages_preserve_weights_and_multiplicities(self):
        independent = SubgraphLibrary(replace(self.config, sharing="independent")).double()
        occurrences = tuple(
            replace(occ, phase_types=types)
            for occ, types in zip(self.placement.occurrences, [(0, 1, 0), (0, 0, 1), (1, 0, 0)])
        )
        placement = replace(self.placement, occurrences=occurrences)
        output = independent(self.x, placement)
        self.assertEqual(output.shape, (5, 2))
        self.assertEqual(independent.parameter_counts(placement), self.model.parameter_counts(self.placement))
        self.assertEqual(len(independent.core_occurrences(placement, 0)), 6)
        malformed = replace(placement, occurrences=(*occurrences[:2], replace(occurrences[2], phase_types=(0, 0, 0))))
        with self.assertRaisesRegex(ValueError, "multiplicity"):
            independent.validate_placement(malformed)

    def test_closed_endpoints_and_actual_adaptation_count(self):
        model = SubgraphLibrary(replace(self.config, ports="closed", closed_port_width=7)).double()
        placement = Placement(
            (Occurrence(0, 0, 0), Occurrence(0, 3, 0), Occurrence(1, 3, 1)),
            {(0, 0): (ENCODER,), (1, 0): ((0, 2), ENCODER), (2, 0): (ENCODER,)},
            ((1, 2),),
        )
        boundary = model.initial_boundary(placement)
        self.assertEqual(boundary["U.0.0"].shape, (4, 2))
        self.assertEqual(boundary["U.1.0"].shape, (4, 7))
        self.assertEqual(boundary["V.0.2"].shape, (7, 4))
        self.assertEqual(boundary["V.1.2"].shape, (2, 4))
        count = model.parameter_counts(placement)
        self.assertEqual(count["adaptation"], sum(p.numel() for p in boundary.values()))
        self.assertEqual(count["prior_total"], sum(p.numel() for p in model.parameters()))
        self.assertEqual(model(self.x, placement, boundary).shape, (5, 2))
        with self.assertRaisesRegex(ValueError, "first phase"):
            model.validate_placement(replace(placement, incoming=placement.incoming | {(1, 1): (ENCODER,)}))

    def test_fast_weights_are_independent_and_use_functional_prior(self):
        params = dict(self.model.named_parameters())
        prior_override = params["prior.U0"] + 2
        actual = functional_call(
            self.model, {"prior.U0": prior_override}, (None, self.placement),
            {"initialize_boundary": True},
        )
        for r in range(3):
            torch.testing.assert_close(actual[f"U.{r}.0"], prior_override)
        self.assertEqual(len({actual[f"U.{r}.0"].data_ptr() for r in range(3)}), 3)
        actual["U.0.0"].sum().backward()
        torch.testing.assert_close(
            params["prior.U0"].grad, torch.ones_like(params["prior.U0"])
        )


if __name__ == "__main__":
    unittest.main()
