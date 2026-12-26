"""Synthetic checks of local FFN repair, separate from language measurements."""
from dataclasses import replace
import unittest

import numpy as np

from functional_reference import SharedRepair, code_trial, factor_step, ffn, local_loss
from gradient_probe import split_factor


class FunctionalReferenceTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.x = rng.normal(0, 0.3, (4, 16))
        self.down = rng.normal(0, 0.3, (4, 5))
        self.dense = [rng.normal(0, 0.4, (5, 4)) for _ in range(2)]
        self.repair = SharedRepair(
            np.rint(self.dense[0] / 0.3).astype(np.int8),
            np.rint(self.dense[1] / 0.3).astype(np.int8),
            0.3, rng.normal(0, 0.2, (5, 2)), rng.normal(0, 0.2, (5, 2)),
            rng.normal(0, 0.2, (2, 4)),
        )
        self.target = ffn(self.dense, self.down, self.x)

    def loss(self, repair):
        return local_loss(repair, self.down, self.x, self.target)

    def test_factor_gradient_decreases_nonlinear_loss(self):
        after = factor_step(self.repair, self.down, self.x, self.target, 0.5)
        self.assertLess(self.loss(after), self.loss(self.repair))

    def test_basis_gradient_matches_finite_difference(self):
        basis = self.repair.basis
        perturbed = basis.copy()
        eps = 1e-5
        perturbed[0, 0] += eps
        plus = self.loss(replace(self.repair, basis=perturbed.copy()))
        perturbed[0, 0] -= 2 * eps
        minus = self.loss(replace(self.repair, basis=perturbed))
        after = factor_step(self.repair, self.down, self.x, self.target, 0.5)
        analytic = (basis - after.basis)[0, 0] / 0.5
        self.assertAlmostEqual(analytic, (plus - minus) / (2 * eps), places=9)

    def test_code_trial_checks_function_before_acceptance(self):
        initial = replace(self.repair, gate_codes=self.repair.gate_codes + 1)
        updated = code_trial(initial, *self.dense, self.down, self.x, self.target)
        self.assertLess(self.loss(updated), self.loss(initial))
        self.assertLessEqual(np.max(abs(updated.gate_codes - initial.gate_codes)), 1)
        perfect_target = ffn(self.repair.projections(), self.down, self.x)
        rejected = code_trial(self.repair, *self.dense, self.down, self.x, perfect_target)
        self.assertIs(rejected, self.repair)

    def test_split_keeps_nonlinear_output(self):
        gate_basis, up_basis = split_factor(self.repair.basis)
        separate = (
            self.repair.scale * self.repair.gate_codes + self.repair.gate_left @ gate_basis,
            self.repair.scale * self.repair.up_codes + self.repair.up_left @ up_basis,
        )
        np.testing.assert_array_equal(
            ffn(separate, self.down, self.x), ffn(self.repair.projections(), self.down, self.x)
        )
