"""Expose GPT-OSS experts as Linear layers, preserving native weights and gating.

PEFT's parameter adapters do not support nonzero dropout. Splitting the packed
experts lets every expert projection use ordinary LoRA with the shared 0.05
dropout, without changing routing, biases, clipping, or the interleaved gate.
The same conversion must be applied before loading a saved adapter.
"""

def split_experts(model, verify=True):
    import torch
    from torch import nn

    class Expert(nn.Module):
        def __init__(self, packed, index):
            super().__init__()
            h, twice_i = packed.gate_up_proj[index].shape
            # Meta construction avoids allocating another copy of base weights.
            self.gate_up_proj = nn.Linear(h, twice_i, bias=False, device="meta")
            self.down_proj = nn.Linear(twice_i // 2, h, bias=False, device="meta")
            self.gate_up_proj.weight = nn.Parameter(packed.gate_up_proj[index].T, requires_grad=False)
            self.gate_up_proj_bias = nn.Parameter(packed.gate_up_proj_bias[index], requires_grad=False)
            self.down_proj.weight = nn.Parameter(packed.down_proj[index].T, requires_grad=False)
            self.down_proj_bias = nn.Parameter(packed.down_proj_bias[index], requires_grad=False)
            self.alpha, self.limit = packed.alpha, packed.limit

        def forward(self, x):
            # Keep bias addition separate, as in the native FP16 implementation;
            # a fused addmm would change rounding before the clipped activation.
            gate_up = self.gate_up_proj(x) + self.gate_up_proj_bias
            gate, up = gate_up[..., ::2], gate_up[..., 1::2]
            gate = gate.clamp(max=self.limit)
            up = up.clamp(min=-self.limit, max=self.limit)
            return self.down_proj((up + 1) * (gate * torch.sigmoid(gate * self.alpha))) + self.down_proj_bias

    class Experts(nn.Module):
        def __init__(self, packed):
            super().__init__()
            self.num_experts = packed.num_experts
            self.linears = nn.ModuleList(Expert(packed, i) for i in range(packed.num_experts))

        def forward(self, hidden_states, router_indices=None, routing_weights=None):
            result = torch.zeros_like(hidden_states)
            # Routing decisions are discrete; selected weights remain differentiable.
            with torch.no_grad():
                mask = torch.nn.functional.one_hot(router_indices, self.num_experts).permute(2, 1, 0)
                active = torch.where(mask.sum(dim=(-1, -2)) > 0)[0].tolist()
            for index in active:
                positions, tokens = torch.where(mask[index])
                output = self.linears[index](hidden_states[tokens])
                output = output * routing_weights[tokens, positions, None]
                result.index_add_(0, tokens, output.to(hidden_states.dtype))
            return result

    checks = []
    for index, layer in enumerate(model.model.layers):
        packed = layer.mlp.experts
        replacement = Experts(packed)
        if verify:
            # Verify every converted layer against its actual installed native
            # implementation, covering all experts and multiple routes per token.
            with torch.no_grad():
                device, dtype = packed.gate_up_proj.device, packed.gate_up_proj.dtype
                generator = torch.Generator(device=device).manual_seed(4200 + index)
                x = torch.randn(packed.num_experts, packed.hidden_size, generator=generator,
                                device=device, dtype=dtype) * 0.1
                routes = torch.stack([torch.arange(packed.num_experts, device=device),
                                      torch.arange(packed.num_experts, device=device).roll(1)], dim=1)
                weights = torch.full(routes.shape, 0.5, device=device, dtype=dtype)
                reference = packed(x, routes, weights)
                actual = replacement(x, routes, weights)
                torch.testing.assert_close(actual, reference, atol=2e-3, rtol=2e-3)
                checks.append({"layer": index, "max_absolute_error": (actual - reference).abs().max().item()})
        layer.mlp.experts = replacement
    model.config.use_cache = False
    return checks
