"""Expose packed Scout expert matrices as Linear layers before NF4 loading."""


def install_quantizable_experts(num_experts=16):
    import torch
    from transformers.activations import ACT2FN
    from transformers.conversion_mapping import (
        get_checkpoint_conversion_mapping,
        register_checkpoint_conversion_mapping,
    )
    from transformers.core_model_loading import ConversionOps, WeightConverter
    from transformers.models.llama4 import modeling_llama4

    if getattr(modeling_llama4.Llama4TextMoe, "_split_nf4_experts", False):
        if modeling_llama4.Llama4TextMoe._num_experts != num_experts:
            raise ValueError("Expert conversion already registered with a different expert count")
        return

    class UnpackExpertWeights(ConversionOps):
        def convert(self, input_dict, source_patterns, target_patterns, **kwargs):
            packed = next(iter(input_dict.values()))
            packed = packed[0] if isinstance(packed, list) else packed
            if packed.ndim != 3 or packed.shape[0] != len(target_patterns):
                raise ValueError(f"Unexpected packed expert shape: {packed.shape}")
            return {target: packed[index].T.contiguous() for index, target in enumerate(target_patterns)}

        @property
        def reverse_op(self):
            return PackExpertWeights()

    class PackExpertWeights(ConversionOps):
        def convert(self, input_dict, source_patterns, target_patterns, **kwargs):
            matrices = [input_dict[source] for source in source_patterns]
            matrices = [matrix[0] if isinstance(matrix, list) else matrix for matrix in matrices]
            return {target_patterns[0]: torch.stack([matrix.T for matrix in matrices])}

        @property
        def reverse_op(self):
            return UnpackExpertWeights()

    class ExpertLinearLayers(torch.nn.Module):
        def __init__(self, config):
            super().__init__()
            self.gate_up_proj = torch.nn.Linear(config.hidden_size, 2 * config.intermediate_size, bias=False)
            self.down_proj = torch.nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
            self.act_fn = ACT2FN[config.hidden_act]

        def forward(self, hidden_states):
            gate, up = self.gate_up_proj(hidden_states).chunk(2, dim=-1)
            return self.down_proj(up * self.act_fn(gate))

    class SplitExperts(torch.nn.Module):
        def __init__(self, config):
            super().__init__()
            self.hidden_size = config.hidden_size
            self.linears = torch.nn.ModuleList(
                ExpertLinearLayers(config) for _ in range(config.num_local_experts)
            )

        def forward(self, hidden_states):
            routed_states = hidden_states.reshape(len(self.linears), -1, self.hidden_size)
            return torch.cat([
                expert(routed_states[index]) for index, expert in enumerate(self.linears)
            ], dim=0)

    class SplitLlama4TextMoe(modeling_llama4.Llama4TextMoe):
        _split_nf4_experts = True
        _num_experts = num_experts

        def __init__(self, config):
            torch.nn.Module.__init__(self)
            if config.num_local_experts != num_experts:
                raise ValueError("Configuration and registered expert conversion disagree")
            self.top_k = config.num_experts_per_tok
            self.hidden_dim = config.hidden_size
            self.num_experts = config.num_local_experts
            self.experts = SplitExperts(config)
            self.router = modeling_llama4.Llama4Router(config)
            self.shared_expert = modeling_llama4.Llama4TextMLP(config)

    conversions = [
        WeightConverter(
            source_patterns=f"feed_forward.experts.{projection}",
            target_patterns=[
                f"feed_forward.experts.linears.{index}.{projection}.weight"
                for index in range(num_experts)
            ],
            operations=[UnpackExpertWeights()],
        )
        for projection in ("gate_up_proj", "down_proj")
    ]
    existing = get_checkpoint_conversion_mapping("llama4_text") or []
    register_checkpoint_conversion_mapping("llama4_text", existing + conversions, overwrite=True)
    modeling_llama4.Llama4TextMoe = SplitLlama4TextMoe
