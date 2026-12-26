"""Small NumPy reference for gate/up repair using a shared input factor.

The reference implements a local FFN objective and a code trial. It does not
implement a language model or a production packing format.
"""
from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class SharedRepair:
    gate_codes: np.ndarray
    up_codes: np.ndarray
    scale: float
    gate_left: np.ndarray
    up_left: np.ndarray
    basis: np.ndarray

    def projections(self):
        gate = self.scale * self.gate_codes + self.gate_left @ self.basis
        up = self.scale * self.up_codes + self.up_left @ self.basis
        return gate, up


def ffn(weights, down, inputs):
    """Apply a SwiGLU block with samples stored in columns."""
    gate, up = (weight @ inputs for weight in weights)
    # Use the equivalent stable sigmoid through logaddexp.
    sigmoid = np.exp(-np.logaddexp(0.0, -gate))
    return down @ (gate * sigmoid * up)


def local_loss(repair, down, inputs, target):
    return float(np.mean((ffn(repair.projections(), down, inputs) - target)**2))


def factor_step(repair, down, inputs, target, learning_rate):
    """Differentiate the true FFN output with respect to L_gate, L_up and B."""
    z = repair.basis @ inputs
    gate = repair.scale * (repair.gate_codes @ inputs) + repair.gate_left @ z
    up = repair.scale * (repair.up_codes @ inputs) + repair.up_left @ z
    sigmoid = np.exp(-np.logaddexp(0.0, -gate))
    silu = gate * sigmoid
    error = down @ (silu * up) - target
    residual_grad = down.T @ (2.0 * error / error.size)
    gate_grad = residual_grad * up * sigmoid * (1 + gate * (1 - sigmoid))
    up_grad = residual_grad * silu
    basis_grad = repair.gate_left.T @ gate_grad + repair.up_left.T @ up_grad
    return replace(
        repair,
        gate_left=repair.gate_left - learning_rate * (gate_grad @ z.T),
        up_left=repair.up_left - learning_rate * (up_grad @ z.T),
        basis=repair.basis - learning_rate * (basis_grad @ inputs.T),
    )


def code_trial(repair, dense_gate, dense_up, down, inputs, target):
    """Accept at most one signed Q4 level per weight only if FFN loss falls."""
    def proposed_codes(dense, left, codes):
        residual = dense - left @ repair.basis
        nearest = np.clip(np.rint(residual / repair.scale), -7, 7)
        return (codes + np.clip(nearest - codes, -1, 1)).astype(codes.dtype)

    trial = replace(
        repair,
        gate_codes=proposed_codes(dense_gate, repair.gate_left, repair.gate_codes),
        up_codes=proposed_codes(dense_up, repair.up_left, repair.up_codes),
    )
    if local_loss(trial, down, inputs, target) < local_loss(repair, down, inputs, target):
        return trial
    return repair
