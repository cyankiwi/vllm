# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Inkling2 MoE layer with compressed-tensors experts (vLLM's `FusedMoE`),
loaded from checkpoint tensors, vs. a dequantized torch reference."""

from types import SimpleNamespace

import pytest
import torch
from compressed_tensors.compressors.pack_quantized.helpers import pack_to_int32

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
    CompressedTensorsConfig,
)
from vllm.models.inkling2.nvidia.moe import Inkling2MoE
from vllm.models.inkling2.nvidia.ops.linear import linear_k_groups
from vllm.platforms import current_platform
from vllm.utils.import_utils import has_humming
from vllm.utils.torch_utils import set_default_torch_dtype

PREFIX = "model.llm.layers.0.mlp"
TARGETS = [r"re:.*mlp\.experts\.\d+\.(gate|up|down)_proj$"]
GROUP = 128
# Intermediate rows are an odd number of 128-wide Hadamard blocks.
MOE_CONFIG = SimpleNamespace(
    hidden_size=512,
    intermediate_size=384,
    n_routed_experts=16,
    n_shared_experts=0,
    num_experts_per_tok=8,
    route_scale=8.0,
    mlp_gate_softcap=4.0,
    mlp_up_softcap=25.0,
    use_gate_bias=True,
)


def _ct_config(bits: int, quip: bool) -> CompressedTensorsConfig:
    weights = {
        "num_bits": bits,
        "type": "int",
        "symmetric": False,
        "strategy": "group",
        "group_size": GROUP,
        "dynamic": False,
    }
    config = {
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "config_groups": {"group_0": {"targets": TARGETS, "weights": weights}},
    }
    if quip:
        apply = [
            {"targets": TARGETS, "location": "input"},
            {"targets": TARGETS, "location": "weight_input", "inverse": True},
        ]
        config["transform_config"] = {
            "config_groups": {
                "v": {"type": "hadamard", "head_dim": 128, "apply": apply}
            }
        }
    return CompressedTensorsConfig.from_config(config)


def _rotate(w: torch.Tensor) -> torch.Tensor:
    """`w` times the orthonormal, symmetric 128-wide Sylvester-Hadamard blocks."""
    h = torch.ones(1, 1, device=w.device)
    while len(h) < 128:
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)))
    return (w.unflatten(-1, (-1, 128)) @ (h / 128**0.5)).flatten(-2)


def _quantize(
    w: torch.Tensor, bits: int
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Packed asymmetric tensors of one projection `[N, K]`, and its
    dequantized weights."""
    qmin, qmax = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    g = w.unflatten(-1, (-1, GROUP))
    low, high = g.amin(-1).clamp(max=0), g.amax(-1).clamp(min=0)
    scale = ((high - low) / (qmax - qmin)).bfloat16()
    zero = (qmin - low / scale.float()).round().clamp(qmin, qmax)
    q = (g / scale.float()[..., None] + zero[..., None]).round().clamp(qmin, qmax)
    dequantized = ((q - zero[..., None]) * scale.float()[..., None]).flatten(-2)
    tensors = {
        "weight_packed": pack_to_int32(q.flatten(-2).to(torch.int8), bits),
        "weight_scale": scale,
        "weight_zero_point": pack_to_int32(zero.to(torch.int8), bits, packed_dim=0),
        "weight_shape": torch.tensor(w.shape),
    }
    return tensors, dequantized


@pytest.mark.skipif(
    not (current_platform.has_device_capability(90) and has_humming()),
    reason="Inkling2 MoE requires Hopper or Blackwell, and Humming",
)
@pytest.mark.parametrize("tokens", [5, 33])
@pytest.mark.parametrize("bits, quip", [(4, False), (4, True), (3, True), (2, True)])
def test_ct_moe_matches_reference(
    dist_init, workspace_init, bits: int, quip: bool, tokens: int
):
    cfg = MOE_CONFIG
    hidden, inter = cfg.hidden_size, cfg.intermediate_size
    vllm_config = VllmConfig()
    with (
        set_current_vllm_config(vllm_config),
        set_default_torch_dtype(torch.bfloat16),
        torch.device("cuda"),
    ):
        moe = Inkling2MoE(cfg, _ct_config(bits, quip), prefix=PREFIX)

    torch.manual_seed(0)
    tensors: list[tuple[str, torch.Tensor]] = []
    experts = []
    for e in range(cfg.n_routed_experts):
        weights = {}
        for proj, n, k, std in (
            ("gate_proj", inter, hidden, 0.05),
            ("up_proj", inter, hidden, 0.1),
            ("down_proj", hidden, inter, 0.1),
        ):
            w = torch.randn(n, k, device="cuda") * std
            w[:, :5] += 0.3  # Zero points away from the middle.
            packed, w = _quantize(_rotate(w) if quip else w, bits)
            weights[proj] = _rotate(w) if quip else w
            tensors += [(f"{e}.{proj}.{key}", t) for key, t in packed.items()]
        experts.append(weights)
    assert list(moe.experts.load_weights(tensors))
    routed = moe.experts.routed_experts
    routed.quant_method.process_weights_after_loading(routed)
    routed.process_weights_after_loading()
    moe.gate.weight.data.normal_(std=0.05)
    moe.gate.bias.data.normal_(std=0.01)

    x = torch.randn(tokens, hidden, device="cuda").bfloat16()
    with set_forward_context(None, vllm_config):
        out = moe(x)

    logits = linear_k_groups(x, moe.gate.weight)
    ids = torch.topk(logits.sigmoid() + moe.gate.bias, cfg.num_experts_per_tok)[1]
    gammas = torch.nn.functional.logsigmoid(logits.gather(1, ids))
    gammas = gammas.softmax(-1) * cfg.route_scale
    ref = torch.zeros(x.shape, device="cuda")
    for t in range(tokens):
        for e, gamma in zip(ids[t].tolist(), gammas[t]):
            w = experts[e]
            gate, up = w["gate_proj"] @ x[t].float(), w["up_proj"] @ x[t].float()
            gate_cap, up_cap = cfg.mlp_gate_softcap, cfg.mlp_up_softcap
            act = gate_cap * torch.tanh(gate / gate_cap) * torch.sigmoid(gate)
            act *= up_cap * torch.tanh(up / up_cap)
            ref[t] += gamma * (w["down_proj"] @ act)
    assert (out - ref).norm() < 0.02 * ref.norm()
