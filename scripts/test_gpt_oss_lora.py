"""Small CPU regression test for the packed-to-Linear expert conversion."""
import unittest
from types import SimpleNamespace

import torch
from torch import nn

from gpt_oss_lora import split_experts


class PackedExperts(nn.Module):
    def __init__(self):
        super().__init__()
        self.num_experts, self.hidden_size, self.intermediate_size = 3, 8, 5
        self.alpha, self.limit = 1.702, 7.0
        self.gate_up_proj = nn.Parameter(torch.randn(3, 8, 10))
        self.gate_up_proj_bias = nn.Parameter(torch.randn(3, 10))
        self.down_proj = nn.Parameter(torch.randn(3, 5, 8))
        self.down_proj_bias = nn.Parameter(torch.randn(3, 8))

    def forward(self, x, router_indices, routing_weights):
        # Independent dense reference, deliberately evaluates all experts.
        outputs = []
        for i in range(self.num_experts):
            gu = x @ self.gate_up_proj[i] + self.gate_up_proj_bias[i]
            gate = gu[:, ::2].clamp(max=self.limit)
            up = gu[:, 1::2].clamp(-self.limit, self.limit)
            hidden = (up + 1) * gate * torch.sigmoid(gate * self.alpha)
            outputs.append(hidden @ self.down_proj[i] + self.down_proj_bias[i])
        stacked = torch.stack(outputs, dim=1)
        selected = stacked[torch.arange(len(x)).unsqueeze(1), router_indices]
        return (selected * routing_weights.unsqueeze(-1)).sum(1)


class ConversionTests(unittest.TestCase):
    def test_output_input_and_routing_gradients(self):
        torch.manual_seed(42)
        packed = PackedExperts().double()
        packed.requires_grad_(False)
        model = SimpleNamespace(model=SimpleNamespace(layers=[SimpleNamespace(mlp=SimpleNamespace(experts=packed))]),
                                config=SimpleNamespace(use_cache=True))
        report = split_experts(model)
        replacement = model.model.layers[0].mlp.experts
        x = torch.randn(6, 8, dtype=torch.float64, requires_grad=True)
        weights = torch.randn(6, 2, dtype=torch.float64).softmax(-1).detach().requires_grad_(True)
        routes = torch.tensor([[0, 1], [2, 0], [1, 2], [0, 2], [1, 0], [2, 1]])
        reference = packed(x, routes, weights)
        expected_grads = torch.autograd.grad(reference.square().sum(), (x, weights))
        actual = replacement(x, routes, weights)
        actual_grads = torch.autograd.grad(actual.square().sum(), (x, weights))
        torch.testing.assert_close(actual, reference)
        for actual_grad, expected_grad in zip(actual_grads, expected_grads):
            torch.testing.assert_close(actual_grad, expected_grad)
        self.assertEqual(len(report), 1)
        self.assertFalse(model.config.use_cache)
        self.assertTrue(all(not p.requires_grad for p in replacement.parameters()))


if __name__ == "__main__":
    unittest.main()
