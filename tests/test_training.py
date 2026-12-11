"""Numerical checks for the boundary-only inner loop."""

import unittest

import torch
from torch import nn

from nsgraph.training import (
    Episode,
    adapt_boundary,
    episode_loss,
    evaluate_episode,
    freeze_external,
    train_step,
)


class ScalarLibrary(nn.Module):
    """Two uses of one bank weight with independently adaptable boundary copies."""

    def __init__(self):
        super().__init__()
        self.kernel = nn.Parameter(torch.tensor(0.8, dtype=torch.float64))
        self.prior = nn.Parameter(torch.tensor(0.4, dtype=torch.float64))
        self.encoder = nn.Linear(1, 1, bias=False, dtype=torch.float64)
        self.head = nn.Linear(1, 1, bias=False, dtype=torch.float64)
        with torch.no_grad():
            self.encoder.weight.fill_(1)
            self.head.weight.fill_(1)

    def initial_boundary(self, placement):
        return {"ports": self.prior.expand(2).clone()}

    def forward(self, x, placement, boundary):
        x = self.encoder(x)
        ports = boundary["ports"]
        features = torch.tanh(x * self.kernel)
        return self.head(features * ports[0] + features.square() * ports[1])


def make_episode(target_shift=0):
    support_x = torch.tensor([[0.6], [-0.8]], dtype=torch.float64)
    query_x = torch.tensor([[1.1], [0.2]], dtype=torch.float64)
    support_y = torch.tensor([[0.7], [0.4]], dtype=torch.float64)
    query_y = torch.tensor([[0.2], [0.8]], dtype=torch.float64)
    return Episode(support_x, support_y + target_shift, query_x, query_y, None)


class TrainingTests(unittest.TestCase):
    def test_boundary_adaptation_is_episode_local(self):
        model = ScalarLibrary()
        original = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
        first_episode = make_episode()
        first = adapt_boundary(model, first_episode, steps=2, lr=0.3)
        first_values = first["ports"].detach().clone()
        other = adapt_boundary(model, make_episode(1), steps=2, lr=0.3)
        torch.testing.assert_close(first["ports"], first_values, rtol=0, atol=0)
        self.assertNotEqual(first_values[0].item(), first_values[1].item())
        self.assertFalse(torch.allclose(first_values, other["ports"]))
        for name, parameter in model.named_parameters():
            torch.testing.assert_close(parameter, original[name], rtol=0, atol=0)
            self.assertIsNone(parameter.grad)

    def test_full_meta_gradients_match_finite_differences(self):
        model = ScalarLibrary()
        episode = make_episode()
        parameters = (model.kernel, model.prior)
        gradients = torch.autograd.grad(episode_loss(model, episode, steps=3, lr=0.3), parameters)
        epsilon = 1e-5
        for parameter, gradient in zip(parameters, gradients, strict=True):
            original = parameter.detach().clone()
            try:
                losses = []
                for direction in (1, -1):
                    with torch.no_grad():
                        parameter.copy_(original + direction * epsilon)
                    losses.append(episode_loss(model, episode, steps=3, lr=0.3).item())
            finally:
                with torch.no_grad():
                    parameter.copy_(original)
            expected = (losses[0] - losses[1]) / (2 * epsilon)
            self.assertAlmostEqual(gradient.item(), expected, places=8)

    def test_first_order_keeps_query_values_and_prior_identity(self):
        model = ScalarLibrary()
        episode = make_episode()
        full = adapt_boundary(model, episode, steps=3, lr=0.3)
        first_order = adapt_boundary(model, episode, steps=3, lr=0.3, mode="first_order")
        torch.testing.assert_close(full["ports"], first_order["ports"], rtol=0, atol=0)
        query_loss = episode_loss(model, episode, steps=3, lr=0.3, mode="first_order")
        kernel_grad, prior_grad = torch.autograd.grad(query_loss, (model.kernel, model.prior))
        fixed_ports = full["ports"].detach().requires_grad_()
        direct_loss = nn.functional.mse_loss(
            model(episode.query_x, episode.placement, {"ports": fixed_ports}), episode.query_y
        )
        direct_kernel, direct_ports = torch.autograd.grad(direct_loss, (model.kernel, fixed_ports))
        torch.testing.assert_close(kernel_grad, direct_kernel)
        torch.testing.assert_close(prior_grad, direct_ports.sum())
        full_kernel, full_prior = torch.autograd.grad(
            episode_loss(model, episode, steps=3, lr=0.3), (model.kernel, model.prior)
        )
        self.assertGreater(abs(full_kernel.item() - kernel_grad.item()), 1e-6)
        self.assertGreater(abs(full_prior.item() - prior_grad.item()), 1e-6)

    def test_joint_training_then_freeze_and_meta_train(self):
        model = ScalarLibrary()
        episode = make_episode()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        before_joint = model.encoder.weight.detach().clone()
        train_step(model, optimizer, [episode], lr=0.3, mode="joint")
        self.assertFalse(torch.equal(before_joint, model.encoder.weight))
        external = [*model.encoder.parameters(), *model.head.parameters()]
        frozen_values = [parameter.detach().clone() for parameter in external]
        freeze_external(model)
        before_meta = model.kernel.detach().clone()
        train_step(model, optimizer, [episode, make_episode(1)], steps=2, lr=0.3)
        self.assertFalse(torch.equal(before_meta, model.kernel))
        for value, parameter in zip(frozen_values, external, strict=True):
            self.assertIsNone(parameter.grad)
            torch.testing.assert_close(value, parameter, rtol=0, atol=0)

    def test_evaluation_matches_training_forward_under_no_grad(self):
        model = ScalarLibrary()
        episode = make_episode()
        with torch.no_grad():
            errors = evaluate_episode(model, episode, [0, 1, 5], lr=0.3)
        self.assertEqual(tuple(errors), (0, 1, 5))
        for step, error in errors.items():
            self.assertAlmostEqual(error, episode_loss(model, episode, steps=step, lr=0.3).item())


if __name__ == "__main__":
    unittest.main()
