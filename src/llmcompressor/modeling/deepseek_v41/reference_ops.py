# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# This file is a part of the vllm-ascend project.
"""Pure-torch replacements for the GPU kernels the DeepSeek-V4.1-Flash reference
implementation imports.

The official checkpoint ships ``inference/kernel.py`` built on TileLang. A
calibration forward on NPU (or a CPU unit test) cannot execute it, so
:mod:`llmcompressor.modeling.deepseek_v41.reference_model` registers this module
under the name ``kernel`` before importing the reference ``model.py``. Only the
entry points the reference graph reaches are provided.

``linear`` is not among them: with BF16 weights the reference falls through to
``F.linear`` on its own, so no kernel is involved.

The activation quantizers are quantize-dequantize passes that reproduce the
inference-time storage of the query, key, index and compressed-latent caches
(FP8 with E8M0 scales, FP4 for the indexer and the compressed latent). They
follow the semantics of the TileLang kernels: one scale per ``block_size``
elements of the last dimension, rounded up to a power of two for E8M0 scales,
and saturation at the format maximum.
"""

from functools import cache

import torch

FP8_MAX = 448.0
FP4_MAX = 6.0

# E2M1 magnitudes and the midpoints between consecutive magnitudes. Values are
# rounded to the nearest representable magnitude.
_FP4_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_FP4_MIDPOINTS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


def _e8m0_scale(amax: torch.Tensor, maximum: float, floor: float) -> torch.Tensor:
    """Smallest power of two that keeps ``amax`` within ``maximum``."""
    return torch.exp2(torch.ceil(torch.log2((amax / maximum).clamp_min(floor))))


@cache
def _cpu_e4m3_saturates() -> bool:
    """Match the installed CPU cast's overflow behavior across torch releases."""
    overflow = torch.tensor(480.0, device="cpu", dtype=torch.float32)
    return bool(overflow.to(torch.float8_e4m3fn).float().isfinite())


def _emulate_e4m3(value: torch.Tensor) -> torch.Tensor:
    """Round FP32 to E4M3FN and back using only FP32 operations."""
    magnitude = value.abs()
    bounded = magnitude.clamp_max(FP8_MAX)
    # The minimum normal exponent is -6; subnormals use that bin's spacing.
    exponent = bounded.clamp_min(2**-6).log2().floor()
    spacing = torch.exp2(exponent - 3)
    rounded = (bounded / spacing).round() * spacing
    if not _cpu_e4m3_saturates():
        # At the overflow midpoint 464, ties-to-even selects 448.
        rounded = rounded.masked_fill(magnitude > 464, float("nan"))
    return torch.copysign(rounded, value)


def _round_e4m3(value: torch.Tensor, emulate: bool) -> torch.Tensor:
    if emulate:
        return _emulate_e4m3(value)
    return value.to(torch.float8_e4m3fn).float()


def _quantize_dequantize(
    value: torch.Tensor,
    block_size: int,
    maximum: float,
    *,
    power_of_two_scale: bool,
    scale_dtype: torch.dtype | None = None,
    emulate_e4m3: bool = False,
) -> torch.Tensor:
    """Quantize-dequantize ``value`` per ``block_size`` elements of its last axis."""
    rows = value.reshape(-1, block_size).float()
    amax = rows.abs().amax(dim=1, keepdim=True)
    if maximum == FP8_MAX:
        scale = (amax / FP8_MAX).clamp_min(1e-4)
        if power_of_two_scale:
            scale = torch.exp2(torch.ceil(torch.log2(scale)))
        codes = _round_e4m3((rows / scale).clamp(-FP8_MAX, FP8_MAX), emulate_e4m3)
    elif scale_dtype == torch.float8_e8m0fnu:
        scale = _e8m0_scale(amax, FP4_MAX, 6 * 2**-126)
        codes = _to_fp4(rows / scale)
    else:
        # An E4M3 scale, as used for the compressed KV latent (groups of 16).
        scale = _round_e4m3((amax / FP4_MAX).clamp_min(2**-9), emulate_e4m3)
        codes = _to_fp4(rows / scale)
    return (codes * scale).reshape(value.shape).to(value.dtype)


def _to_fp4(normalized: torch.Tensor) -> torch.Tensor:
    clamped = normalized.clamp(-FP4_MAX, FP4_MAX)
    magnitude = torch.bucketize(
        clamped.abs(), torch.tensor(_FP4_MIDPOINTS, device=clamped.device)
    )
    return torch.tensor(_FP4_MAGNITUDES, device=clamped.device)[magnitude] * torch.sign(
        clamped
    )


def act_quant(
    x: torch.Tensor,
    block_size: int = 128,
    scale_fmt: str | None = None,
    scale_dtype: torch.dtype = torch.float32,
    inplace: bool = False,
    *,
    emulate_e4m3: bool = False,
):
    """Block-wise FP8 quantize-dequantize; mirrors ``kernel.act_quant``."""
    if x.size(-1) % block_size:
        raise ValueError(
            f"last dimension {x.size(-1)} is not divisible by block size {block_size}"
        )
    if not inplace:
        raise NotImplementedError(
            "calibration only uses in-place activation quantization"
        )
    x.copy_(
        _quantize_dequantize(
            x,
            block_size,
            FP8_MAX,
            power_of_two_scale=scale_fmt is not None,
            emulate_e4m3=emulate_e4m3,
        )
    )
    return x


def fp4_act_quant(
    x: torch.Tensor,
    block_size: int = 32,
    inplace: bool = False,
    scale_dtype: torch.dtype = torch.float8_e8m0fnu,
    *,
    emulate_e4m3: bool = False,
):
    """Block-wise FP4 quantize-dequantize; mirrors ``kernel.fp4_act_quant``."""
    if x.size(-1) % block_size:
        raise ValueError(
            f"last dimension {x.size(-1)} is not divisible by block size {block_size}"
        )
    if not inplace:
        raise NotImplementedError(
            "calibration only uses in-place activation quantization"
        )
    x.copy_(
        _quantize_dequantize(
            x,
            block_size,
            FP4_MAX,
            power_of_two_scale=True,
            scale_dtype=scale_dtype,
            emulate_e4m3=emulate_e4m3,
        )
    )
    return x


def fp8_gemm(*args, **kwargs):
    raise NotImplementedError(
        "BF16 calibration weights use F.linear; FP8 GEMM is not required"
    )


def fp4_gemm(*args, **kwargs):
    raise NotImplementedError(
        "BF16 calibration weights use F.linear; FP4 GEMM is not required"
    )


@torch.no_grad()
def hc_split_sinkhorn(
    mixes: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_mult: int = 4,
    sinkhorn_iters: int = 20,
    eps: float = 1e-6,
):
    """Split mixing logits into pre/post/comb; mirrors ``kernel.hc_split_sinkhorn``.

    ``comb`` is made doubly stochastic by a row softmax followed by alternating
    column and row normalization, with ``eps`` added to each normalizing sum.
    """
    batch, seq, _ = mixes.size()
    logits = mixes.reshape(-1, (2 + hc_mult) * hc_mult).float()
    scale, base = hc_scale.float(), hc_base.float()

    pre = torch.sigmoid(logits[:, :hc_mult] * scale[0] + base[:hc_mult]) + eps
    post = 2 * torch.sigmoid(
        logits[:, hc_mult : 2 * hc_mult] * scale[1] + base[hc_mult : 2 * hc_mult]
    )

    comb = logits[:, 2 * hc_mult :].reshape(-1, hc_mult, hc_mult)
    comb = comb * scale[2] + base[2 * hc_mult :].reshape(hc_mult, hc_mult)
    comb = comb.softmax(dim=-1) + eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)

    return (
        pre.view(batch, seq, hc_mult),
        post.view(batch, seq, hc_mult),
        comb.view(batch, seq, hc_mult, hc_mult),
    )


@torch.no_grad()
def sparse_attn(
    q: torch.Tensor,
    kv: torch.Tensor,
    attn_sink: torch.Tensor,
    topk_idxs: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor:
    """Gathered sparse attention; mirrors ``kernel.sparse_attn``.

    ``q`` is ``[b, s, h, d]``, ``kv`` is ``[b, n, d]`` and ``topk_idxs`` is
    ``[b, s, t]`` with ``-1`` marking an unused slot. ``attn_sink`` contributes
    one extra logit per head. A query whose slots are all unused attends to the
    sink only and returns zeros, which is also what the kernel's finite
    ``-1e30`` bound produces. The kernel accumulates probabilities in BF16;
    this reference keeps FP32 throughout.
    """
    batch, seq, heads, dim = q.size()
    width = topk_idxs.size(-1)
    # The reference builds its window indices on CPU and caches them.
    topk_idxs = topk_idxs.to(kv.device)

    valid = topk_idxs != -1
    gathered = kv.gather(
        1,
        topk_idxs.clamp_min(0).reshape(batch, seq * width, 1).expand(-1, -1, dim),
    ).reshape(batch, seq, width, dim)
    scores = (
        torch.einsum("bshd,bstd->bsht", q.float(), gathered.float()) * softmax_scale
    )
    scores = scores.masked_fill(~valid.unsqueeze(2), float("-inf"))

    sink = attn_sink.float().reshape(1, 1, heads, 1).expand(batch, seq, heads, 1)
    weights = torch.cat([scores, sink], dim=-1).softmax(dim=-1)
    output = torch.einsum("bsht,bstd->bshd", weights[..., :width], gathered.float())
    return output.to(q.dtype)
