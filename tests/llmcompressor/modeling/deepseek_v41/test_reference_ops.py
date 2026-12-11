# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# This file is a part of the vllm-ascend project.
"""Tests for the torch replacements of the reference implementation's GPU kernels.

Each replacement is checked against a direct, loop-based statement of what the
TileLang kernel computes, so the tests do not depend on the official code.
"""

import math

import pytest
import torch

from llmcompressor.modeling.deepseek_v41 import reference_ops


def test_e4m3_emulation_matches_native_cpu_at_rounding_boundaries():
    representable = (
        torch.arange(127, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    )
    midpoints = torch.cat(
        [(representable[:-1] + representable[1:]) / 2, torch.tensor([464.0])]
    )
    positive = torch.cat(
        [
            representable,
            midpoints,
            midpoints.nextafter(torch.zeros_like(midpoints)),
            midpoints.nextafter(torch.full_like(midpoints, torch.inf)),
            torch.tensor([torch.inf, torch.nan]),
        ]
    )
    values = torch.cat([positive, -positive])
    expected = values.to(torch.float8_e4m3fn).float()
    actual = reference_ops._emulate_e4m3(values)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0, equal_nan=True)
    assert torch.equal(actual[actual == 0].signbit(), expected[expected == 0].signbit())


def test_e4m3_emulation_can_match_a_nonsaturating_cpu_cast(monkeypatch):
    monkeypatch.setattr(reference_ops, "_cpu_e4m3_saturates", lambda: False)
    values = torch.tensor([464.0, 464.01, 480.0, -torch.inf])
    expected = torch.tensor([448.0, torch.nan, torch.nan, torch.nan])
    torch.testing.assert_close(
        reference_ops._emulate_e4m3(values), expected, atol=0, rtol=0, equal_nan=True
    )


def _reference_sinkhorn(mixes, hc_scale, hc_base, hc_mult, iters, eps):
    pre = torch.sigmoid(mixes[..., :hc_mult] * hc_scale[0] + hc_base[:hc_mult]) + eps
    post = 2 * torch.sigmoid(
        mixes[..., hc_mult : 2 * hc_mult] * hc_scale[1] + hc_base[hc_mult : 2 * hc_mult]
    )
    comb = (
        mixes[..., 2 * hc_mult :].reshape(*mixes.shape[:-1], hc_mult, hc_mult)
        * hc_scale[2]
    )
    comb = comb + hc_base[2 * hc_mult :].reshape(hc_mult, hc_mult)
    comb = comb.softmax(-1) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre, post, comb


def test_hc_split_sinkhorn_matches_the_kernel_recipe():
    generator = torch.Generator().manual_seed(0)
    hc_mult, iters, eps = 4, 20, 1e-6
    mixes = torch.randn(3, 5, (2 + hc_mult) * hc_mult, generator=generator)
    hc_scale = torch.tensor([0.7, 1.3, 0.9])
    hc_base = torch.randn((2 + hc_mult) * hc_mult, generator=generator)

    pre, post, comb = reference_ops.hc_split_sinkhorn(
        mixes, hc_scale, hc_base, hc_mult, iters, eps
    )

    expected = _reference_sinkhorn(mixes, hc_scale, hc_base, hc_mult, iters, eps)
    for actual, wanted, name in zip(
        (pre, post, comb), expected, ("pre", "post", "comb")
    ):
        torch.testing.assert_close(
            actual, wanted, atol=1e-6, rtol=1e-5, msg=lambda m: f"{name}: {m}"
        )
    torch.testing.assert_close(
        comb.sum(-1), torch.ones(comb.shape[:-1]), atol=5e-4, rtol=0
    )
    torch.testing.assert_close(
        comb.sum(-2), torch.ones(comb.shape[:-1]), atol=5e-4, rtol=0
    )


def _dense_sparse_attention(q, kv, sink, topk_idxs, scale):
    """Attention over the gathered slots plus the sink, one query at a time."""
    batch, seq, heads, _ = q.shape
    output = torch.zeros_like(q)
    for b in range(batch):
        for s in range(seq):
            positions = [int(index) for index in topk_idxs[b, s] if index >= 0]
            if not positions:
                continue
            keys = kv[b, positions]
            logits = torch.einsum("hd,td->ht", q[b, s].float(), keys.float()) * scale
            weights = torch.cat(
                [logits, sink.float().reshape(heads, 1)], dim=-1
            ).softmax(-1)
            output[b, s] = torch.einsum("ht,td->hd", weights[:, :-1], keys.float()).to(
                q.dtype
            )
    return output


def test_sparse_attn_matches_dense_attention_with_unused_slots():
    generator = torch.Generator().manual_seed(1)
    batch, seq, heads, dim, width = 2, 5, 3, 16, 7
    q = torch.randn(batch, seq, heads, dim, generator=generator)
    kv = torch.randn(batch, 6, dim, generator=generator)
    sink = torch.randn(heads, generator=generator)
    # Slot 0 of every query and every slot of query 3 are unused.
    topk_idxs = torch.randint(0, kv.shape[1], (batch, seq, width), generator=generator)
    topk_idxs[..., 0] = -1
    topk_idxs[:, 3, :] = -1

    output = reference_ops.sparse_attn(q, kv, sink, topk_idxs, dim**-0.5)

    expected = _dense_sparse_attention(q, kv, sink, topk_idxs, dim**-0.5)
    torch.testing.assert_close(output, expected, atol=1e-5, rtol=1e-5)
    assert torch.equal(output[:, 3], torch.zeros_like(output[:, 3]))


def _quantize_in_place(quantize, value, scale_dtype):
    if quantize is reference_ops.act_quant:
        quantize(value, 32, "ue8m0", scale_dtype, True)
    else:
        quantize(value, 32, True, scale_dtype)


@pytest.mark.parametrize(
    "quantize",
    [reference_ops.act_quant, reference_ops.fp4_act_quant],
    ids=["fp8", "fp4"],
)
@pytest.mark.parametrize(
    "scale_dtype", [torch.float8_e8m0fnu, torch.float8_e4m3fn], ids=["e8m0", "e4m3"]
)
def test_activation_quantize_dequantize_stays_within_the_format(quantize, scale_dtype):
    generator = torch.Generator().manual_seed(2)
    value = torch.randn(64, 256, generator=generator) * 30
    original = value.clone()

    _quantize_in_place(quantize, value, scale_dtype)

    assert torch.isfinite(value).all()
    # Quantization is lossy but close: a few percent of relative RMS error.
    error = (value - original).square().mean().sqrt() / original.square().mean().sqrt()
    assert error < 0.2
    amax = original.reshape(64, 8, 32).abs().amax(-1, keepdim=True)
    if scale_dtype == torch.float8_e8m0fnu:
        # The scale is rounded up, so the code range covers the block. A value
        # just below a code can still round up to the next code, by at most
        # half a code spacing (1/12 of the maximum for FP4).
        assert torch.all(value.reshape(64, 8, 32).abs() <= amax * 1.21)
    else:
        # An E4M3 scale rounds to nearest, which the kernel accepts as well.
        assert torch.all(value.reshape(64, 8, 32).abs() <= amax * 1.07)


def test_fp8_gemm_is_not_silently_replaced():
    with pytest.raises(NotImplementedError):
        reference_ops.fp8_gemm()
    with pytest.raises(NotImplementedError):
        reference_ops.fp4_gemm()


def test_e8m0_scale_is_a_power_of_two_that_avoids_saturation():
    amax = torch.tensor([1e-3, 0.7, 448.0, 1000.0])
    scale = reference_ops._e8m0_scale(amax, reference_ops.FP4_MAX, 6 * 2**-126)
    assert torch.all(torch.log2(scale) == torch.log2(scale).round())
    assert torch.all(scale * reference_ops.FP4_MAX >= amax)
    assert torch.all(scale * reference_ops.FP4_MAX < amax * 2 + 1e-9)
    assert math.isclose(
        reference_ops._e8m0_scale(amax, reference_ops.FP4_MAX, 6 * 2**-126)[0].item(),
        2**-12,
        rel_tol=1e-6,
    )
