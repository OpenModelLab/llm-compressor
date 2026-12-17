# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# This file is a part of the vllm-ascend project.
"""Smoothing keeps the float output and reduces the quantized reconstruction error."""

import pytest
import torch
from compressed_tensors.compressors.pack_quantized.helpers import unpack_from_int32

from llmcompressor.modeling.deepseek_v41 import export, smoothing
from llmcompressor.modifiers.transform.flex_smooth import search as smooth_search

ALPHA_GRID = tuple(round(index / 20, 2) for index in range(21))


def _expert_inputs(tokens, inputs, intermediate, generator):
    x = torch.randn(tokens, inputs, generator=generator)
    w1 = torch.randn(intermediate, inputs, generator=generator) / inputs**0.5
    w3 = torch.randn(intermediate, inputs, generator=generator) / inputs**0.5
    w2 = (
        torch.randn(2 * intermediate, intermediate, generator=generator)
        / intermediate**0.5
    )
    # silu(w1 x) * (w3 x), without the SwiGLU clamp.
    activations = torch.nn.functional.silu(x @ w1.T) * (x @ w3.T)
    return activations, w3, w2


def test_up_down_smoothing_keeps_the_float_output():
    generator = torch.Generator().manual_seed(0)
    activations, w3, w2 = _expert_inputs(64, 128, 256, generator)
    expected = activations @ w2.T

    w3_module = torch.nn.Linear(w3.shape[1], w3.shape[0], bias=False)
    w2_module = torch.nn.Linear(w2.shape[1], w2.shape[0], bias=False)
    w3_module.weight.data, w2_module.weight.data = w3.clone(), w2.clone()
    result = smoothing.smooth_up_down(w3_module, w2_module, activations)

    assert result["alpha"] in ALPHA_GRID
    assert len(result["losses"]) == 21
    scale = result["scale"]
    # The scale is applied to the down projection's inputs and undone on the up
    # projection's outputs, so the float product is unchanged.
    torch.testing.assert_close(w2_module.weight, w2 * scale, rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(
        w3_module.weight, w3 / scale.unsqueeze(-1), rtol=1e-4, atol=1e-6
    )
    produced = (activations / scale) @ w2_module.weight.T
    assert ((produced - expected).norm() / expected.norm()).item() < 1e-4


def test_up_down_search_lowers_the_int4_reconstruction_error():
    generator = torch.Generator().manual_seed(1)
    activations, w3, w2 = _expert_inputs(256, 128, 256, generator)
    # One intermediate channel with a large outlier is hard to keep in INT4.
    activations[:, 7] *= 40

    alpha, losses = smoothing.search_up_down_alpha(activations, w2, step=10)

    assert losses[ALPHA_GRID.index(alpha)] == min(losses)
    assert losses[ALPHA_GRID.index(alpha)] < losses[0]


def test_up_down_search_scores_the_fixed_swiglu_clamp():
    up = torch.tensor([[0.25, 8.0], [-0.5, -12.0], [1.0, 5.0]])
    limit = 10.0
    gate = torch.tensor([[0.25], [0.5], [0.75]])
    activations = up.clamp(-limit, limit) * gate
    weight = torch.tensor([[0.75, -0.125], [-0.25, 1.0]])
    _, losses = smoothing.search_up_down_alpha(
        activations, weight, 2, up_outputs=up, swiglu_limit=limit
    )
    scale = activations.abs().mean(dim=0)
    scaled = (up / scale).clamp(-limit, limit) * gate
    expected = (
        smoothing.smooth_search._row_int8(scaled)
        @ smoothing._int4_fake_quant(weight * scale, 2).T
    )
    golden = activations @ weight.T
    loss = (expected - golden).square().mean().sqrt() / golden.square().mean().sqrt()
    assert abs(losses[-1] - loss.item()) < 1e-6


@pytest.mark.parametrize("limit", [0.0, 0.5])
def test_full_expert_scores_match_exported_int4(limit):
    """Check the shortlist against real packed weights and nonuniform routing."""
    rng = torch.Generator().manual_seed(13)
    x = torch.randn(12, 32, generator=rng)
    x[0].zero_()
    routes = torch.rand(12, 1, generator=rng)
    w1, w2, w3 = (torch.randn(32, 32, generator=rng).bfloat16() for _ in range(3))

    def swiglu(gate, up):
        if limit:
            gate = gate.clamp(max=limit)
            up = up.clamp(-limit, limit)
        return torch.nn.functional.silu(gate) * up * routes

    def int8(value):
        scale = value.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127
        return (value / scale).round().clamp(-127, 127) * scale

    scope = export.QuantScope(expert_step=50)

    def packed(weight):
        name = "layers.0.ffn.experts.0.w1"
        tensors = export.quantized_state(name, weight, scope.scheme_for(name))
        codes = unpack_from_int32(
            tensors[name + ".weight_packed"], 4, tensors[name + ".weight_shape"]
        )
        return codes.float() * tensors[name + ".weight_scale"].float()

    activations = swiglu(x @ w1.float().T, x @ w3.float().T)
    golden = activations @ w2.float().T
    # A tied coarse cutoff must prefer the larger alpha. Identity is extra.
    coarse = {"alpha": 0.2, "losses": [4, 3, 3, 2, 1] + [5] * 16}
    result = smoothing.rerank_expert(
        coarse, activations, w2, x, routes, w1, w3, limit, 50
    )
    candidates = result["rerank"]["candidates"]
    assert [c["alpha"] for c in candidates] == [0, 0.1, 0.15, 0.2]
    gate = int8(x) @ packed(w1).T
    for candidate in candidates:
        scale = activations.abs().mean(0).pow(candidate["alpha"]).clamp_min(1e-5)
        up = int8(x) @ packed((w3 / scale[:, None]).bfloat16()).T
        output = int8(swiglu(gate, up)) @ packed((w2 * scale).bfloat16()).T
        loss = (output - golden).norm() / golden.norm()
        assert candidate["loss"] == pytest.approx(loss.item(), abs=1e-6)


def test_up_down_smoothing_without_tokens_is_skipped():
    w3 = torch.nn.Linear(8, 4, bias=False)
    w2 = torch.nn.Linear(4, 8, bias=False)
    before = (w3.weight.clone(), w2.weight.clone())
    # An expert that no calibration token reaches records nothing at all.
    recorder = smoothing.ActivationRecorder()
    result = smoothing.smooth_up_down(w3, w2, recorder.concatenated())
    assert result == {"alpha": None, "scale": None, "losses": []}
    assert torch.equal(w3.weight, before[0]) and torch.equal(w2.weight, before[1])


def test_norm_linear_smoothing_keeps_the_float_output():
    generator = torch.Generator().manual_seed(2)
    tokens, width = 96, 128
    activations = torch.randn(tokens, width, generator=generator)
    activations = activations / activations.square().mean(-1, keepdim=True).sqrt()
    consumers = [torch.nn.Linear(width, 64, bias=False) for _ in range(2)]
    for consumer in consumers:
        consumer.weight.data.normal_(0.0, 0.05, generator=generator)
    norm = torch.nn.RMSNorm(width)
    expected = sum(activations @ consumer.weight.T for consumer in consumers)

    result = smoothing.smooth_norm_linear(norm, consumers, activations)

    assert result["alpha"] in ALPHA_GRID and result["beta"] in ALPHA_GRID
    result["scale"]
    # The norm now divides by the scale and every consumer multiplies by it.
    produced = sum(
        (activations * norm.weight) @ consumer.weight.T for consumer in consumers
    )
    assert ((produced - expected).norm() / expected.norm()).item() < 1e-4


def test_norm_linear_search_joins_the_consumers_like_the_reference():
    generator = torch.Generator().manual_seed(3)
    tokens, width = 64, 128
    activations = torch.randn(tokens, width, generator=generator)
    consumers = [
        torch.nn.Linear(width, 32, bias=False),
        torch.nn.Linear(width, 128, bias=False),
    ]
    for consumer in consumers:
        consumer.weight.data.normal_(0.0, 0.05, generator=generator)
    joined = torch.cat([c.weight.detach().float() for c in consumers], dim=0)
    expected = smooth_search.search_alpha_beta(activations, joined)

    result = smoothing.smooth_norm_linear(
        torch.nn.RMSNorm(width), consumers, activations
    )

    assert result["alpha"] == expected.alpha
    assert result["beta"] == expected.beta


def test_search_keeps_evenly_spaced_rows_only():
    activations = torch.arange(100.0).reshape(100, 1)
    kept = smoothing._search_tokens(activations, 10)
    assert kept.shape == (10, 1)
    assert kept[0, 0] == 0 and kept[-1, 0] == 99
    assert smoothing._search_tokens(activations, 0) is activations


def test_recorder_keeps_the_first_positional_input():
    recorder = smoothing.ActivationRecorder()
    module = torch.nn.Linear(4, 4)
    handle = module.register_forward_pre_hook(recorder)
    module(torch.ones(2, 3, 4))
    module(torch.full((5, 4), 2.0))
    handle.remove()

    stacked = recorder.concatenated()
    assert stacked.shape == (11, 4)
    assert set(stacked.unique().tolist()) == {1.0, 2.0}
    with pytest.raises(TypeError):
        recorder(module, ())
