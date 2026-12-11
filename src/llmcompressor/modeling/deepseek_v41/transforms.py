# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# This file is a part of the vllm-ascend project.
"""Offline QuaRot transforms for the DeepSeek-V4.1-Flash reference model.

The residual stream is right-rotated by a block-diagonal signed Hadamard matrix
``R`` (identical 32x32 blocks, seed 1234). A linear ``y = x Wᵀ`` whose input
lives in the stream takes ``W ← W R`` ("right"); one whose output returns to
the stream takes ``W ← Rᵀ W`` ("left"). RMSNorm statistics are invariant under
``R``, so each norm's gain is folded into its consumers first.

What keeps the function unchanged, per part of the reference model:

* Hyper-connections. ``hc_pre``/``hc_post`` are linear in every residual copy
  and the RMS statistic is taken jointly over all copies, so both are
  invariant. The mixing logits are ``hc_fn · flatten(x)``; each ``dim``-wide
  slice of ``hc_*_fn`` is therefore right-rotated as well.
* Attention. ``wq_a``/``wkv`` and the compressor/indexer projections read the
  stream (right). The query latent gets its own shifted rotation ``Rq``:
  ``wq_a`` is left-rotated by ``Rq`` and ``wq_b``/``indexer.wq_b`` are
  right-rotated by it. ``wo_b`` returns to the stream (left). ``wo_a``,
  ``kv_norm`` and the caches are untouched because RoPE and the attention
  scores act on unchanged values.
* MoE. The gate and ``w1``/``w3`` read the stream (right); ``w2`` returns
  (left). SwiGLU and its clamp act on the unchanged intermediate activations.
* Engram. The gate is a trilinear form of the stream, the key and a diagonal
  weight, which no rotation preserves. The key rows of ``engram.wkv`` stay in
  the original basis and only the value rows are rotated; the serving runtime
  undoes the rotation of the stream before gating, which is why the rotation
  matrix is exported with the checkpoint.
* DSpark draft. Draft layers are not rotated. ``mtp.0.main_proj`` maps the
  rotated target hidden states into the draft basis (right), and the draft
  needs unrotated copies of the embedding and the head, exported under
  ``mtp.0.embed.weight`` and ``mtp.{last}.head.weight``.
"""

import torch

from llmcompressor.modifiers.transform.quarot.rotation import (
    HadamardRotation,
    make_hadamard_rotation,
)

ROTATION_SEED = 1234
ROTATION_BLOCK = 32
ROTATION_CONFIG = {
    "value_projection_rotated": True,
    "value_basis": "quarot_global",
    "key_and_gate_basis": "original",
    "runtime_delta_rotation": False,
}


def make_stream_rotation(size: int) -> HadamardRotation:
    """The residual-stream rotation ``R``: identical signed 32x32 Hadamard blocks."""
    return make_hadamard_rotation(size, block_size=ROTATION_BLOCK, seed=ROTATION_SEED)


def make_query_rotation(size: int) -> HadamardRotation:
    """The query-latent rotation ``Rq``, a shifted variant built from the same seed."""
    return make_hadamard_rotation(
        size, block_size=ROTATION_BLOCK, shifted=True, seed=ROTATION_SEED
    )


@torch.no_grad()
def right_rotate(value: torch.Tensor, rotation: HadamardRotation) -> torch.Tensor:
    """``value @ R`` for a tensor whose last axis spans the rotation space."""
    return rotation.apply(value.float()).to(value.dtype)


@torch.no_grad()
def left_rotate(value: torch.Tensor, rotation: HadamardRotation) -> torch.Tensor:
    """``Rᵀ @ value`` for a tensor whose last axis spans the rotation space.

    ``value`` is a weight of shape ``[outputs, inputs]``; the rotation applies
    to the outputs, so this is ``Rᵀ W``.
    """
    return right_rotate(value.T, rotation).T


@torch.no_grad()
def fold_into(norm_weight: torch.Tensor, weights: list[torch.Tensor]) -> None:
    """Apply ``W ← W diag(gain)`` in place for every consumer and reset the gain."""
    gain = norm_weight.float()
    for weight in weights:
        weight.copy_((weight.float() * gain).to(weight.dtype))
    norm_weight.fill_(1)


def _weight(module) -> torch.Tensor:
    """The input-contracting weight of a consumer (a Linear or the raw gate)."""
    return module.weight


@torch.no_grad()
def rotate_attn_norm(attn, attn_norm, stream: HadamardRotation) -> None:
    """Fuse ``attn_norm`` and right-rotate every consumer that reads the stream."""
    consumers = [attn.wq_a, attn.wkv]
    if attn.compressor is not None:
        consumers.append(attn.compressor.wkv)
        if hasattr(attn.compressor, "wgate"):
            consumers.append(attn.compressor.wgate)
    if attn.indexer is not None:
        consumers.append(attn.indexer.weights_proj)
    fold_into(attn_norm.weight, [_weight(consumer) for consumer in consumers])
    for consumer in consumers:
        weight = _weight(consumer)
        weight.copy_(right_rotate(weight, stream))


@torch.no_grad()
def rotate_query_space(attn, stream: HadamardRotation, query: HadamardRotation) -> None:
    """Rotate the query latent: left on its producer, right on its consumers.

    ``wq_a`` already carries the stream rotation of its input from
    :func:`rotate_attn_norm`; this adds ``Rqᵀ`` on its output.
    """
    consumers = [attn.wq_b]
    if attn.indexer is not None:
        consumers.append(attn.indexer.wq_b)
    fold_into(attn.q_norm.weight, [_weight(consumer) for consumer in consumers])
    attn.wq_a.weight.copy_(left_rotate(attn.wq_a.weight, query))
    for consumer in consumers:
        weight = _weight(consumer)
        weight.copy_(right_rotate(weight, query))


@torch.no_grad()
def rotate_ffn_norm(ffn, ffn_norm, stream: HadamardRotation) -> None:
    """Fuse ``ffn_norm`` and right-rotate the gate and the up projections."""
    consumers = [ffn.gate, ffn.shared_experts.w1, ffn.shared_experts.w3]
    for expert in ffn.experts:
        if expert is not None:
            consumers += [expert.w1, expert.w3]
    fold_into(ffn_norm.weight, [_weight(consumer) for consumer in consumers])
    for consumer in consumers:
        weight = _weight(consumer)
        weight.copy_(right_rotate(weight, stream))


@torch.no_grad()
def rotate_returning_weights(block, stream: HadamardRotation) -> None:
    """Left-rotate the weights whose output is written back into the stream."""
    weights = [block.attn.wo_b.weight, block.ffn.shared_experts.w2.weight]
    weights += [expert.w2.weight for expert in block.ffn.experts if expert is not None]
    for weight in weights:
        weight.copy_(left_rotate(weight, stream))


@torch.no_grad()
def rotate_hyper_connections(block, stream: HadamardRotation) -> None:
    """Right-rotate each ``dim``-wide slice of the mixing projections."""
    for name in ("hc_attn_fn", "hc_ffn_fn"):
        projection = getattr(block, name)
        stacked = projection.reshape(projection.shape[0], block.hc_mult, stream.size)
        projection.copy_(right_rotate(stacked, stream).reshape(projection.shape))


@torch.no_grad()
def rotate_engram_value(engram, stream: HadamardRotation) -> None:
    """Left-rotate only the value rows of ``engram.wkv``; the key rows stay as is."""
    wkv = engram.wkv.weight
    if wkv.shape[0] != engram.hc_mult * engram.dim + engram.dim:
        raise ValueError(
            f"engram.wkv has {wkv.shape[0]} outputs, "
            "expected hc_mult keys and one value"
        )
    wkv[-engram.dim :].copy_(left_rotate(wkv[-engram.dim :], stream))


def inverse(rotation: HadamardRotation) -> HadamardRotation:
    """The transpose of a block-diagonal orthogonal rotation."""
    return HadamardRotation(
        size=rotation.size,
        block=rotation.block.T.contiguous(),
        shifted=rotation.shifted,
    )


@torch.no_grad()
def engram_forward(
    engram,
    stream: torch.Tensor,
    hash_ids: torch.Tensor,
    inverse_stream: HadamardRotation,
):
    """Engram layer of a rotated checkpoint, as the serving runtime evaluates it.

    The gate is a trilinear form of the residual stream, the lookup key and a
    diagonal weight, so it is evaluated in the original basis: the stream is
    un-rotated for the gate only. The key rows of ``wkv`` are unrotated and its
    value rows are rotated, so the value is added to the stream in place.
    """
    kv = engram.wkv(engram.embed(hash_ids).flatten(-2))
    key, value = kv.split([engram.hc_mult * engram.dim, engram.dim], dim=-1)
    key = key.float().unflatten(-1, (engram.hc_mult, engram.dim))
    weight = engram.q_weight.float() * engram.k_weight.float()
    hidden = right_rotate(stream.float(), inverse_stream)
    rstd = torch.rsqrt(hidden.square().mean(-1) + engram.eps) * torch.rsqrt(
        key.square().mean(-1) + engram.eps
    )
    dot = (hidden * weight * key).sum(-1) * rstd * engram.dim**-0.5
    gate = torch.sigmoid(
        torch.copysign(dot.abs().clamp_min(engram.clamp_value).sqrt(), dot)
    )
    return (stream.float() + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(
        stream.dtype
    )


@torch.no_grad()
def rotate_block(block, stream: HadamardRotation, query: HadamardRotation) -> None:
    """Apply every weight-only QuaRot transform of one backbone block in place."""
    rotate_attn_norm(block.attn, block.attn_norm, stream)
    rotate_query_space(block.attn, stream, query)
    rotate_ffn_norm(block.ffn, block.ffn_norm, stream)
    rotate_returning_weights(block, stream)
    rotate_hyper_connections(block, stream)
    if block.engram is not None:
        rotate_engram_value(block.engram, stream)


def rotate_embedding(weight: torch.Tensor, stream: HadamardRotation) -> torch.Tensor:
    """Token embeddings enter the stream already rotated."""
    return right_rotate(weight, stream)


def rotate_head(
    head_weight: torch.Tensor, norm_weight: torch.Tensor, stream: HadamardRotation
) -> torch.Tensor:
    """Fold the final norm into the head, then right-rotate: ``head diag(gain) R``."""
    folded = head_weight.float() * norm_weight.float()
    return right_rotate(folded, stream)


def rotate_aligner_output(
    weight: torch.Tensor, bias: torch.Tensor | None, stream: HadamardRotation
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """``aligner.w2`` writes image features into the stream.

    Both the weight and its bias are left-rotated.
    """
    rotated_bias = None if bias is None else left_rotate(bias.unsqueeze(0), stream)[0]
    return left_rotate(weight, stream), rotated_bias


def rotate_main_proj(weight: torch.Tensor, stream: HadamardRotation) -> torch.Tensor:
    """``mtp.0.main_proj`` reads concatenated stream states; rotate each copy."""
    width = stream.size
    if weight.shape[1] % width:
        raise ValueError(
            f"main_proj input width {weight.shape[1]} is not a multiple of {width}"
        )
    stacked = weight.reshape(weight.shape[0], -1, width)
    return right_rotate(stacked, stream).reshape(weight.shape)
