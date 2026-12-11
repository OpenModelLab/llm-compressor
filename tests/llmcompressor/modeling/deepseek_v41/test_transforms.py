# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# This file is a part of the vllm-ascend project.
"""QuaRot transforms leave the float reference model unchanged.

Every test compares a rotated model against the original one. The residual
stream of the rotated model lives in the rotated basis, so stream values are
compared after mapping them back with ``Rᵀ``.
"""

import torch

from llmcompressor.modeling.deepseek_v41 import pipeline, transforms

from .conftest import make_reference, requires_official, rotated_copy


def _to_original(value, dense):
    return torch.einsum("...d,de->...e", value, dense.T)


def _relative(actual, expected):
    return ((actual - expected).norm() / expected.norm()).item()


def _run(reference, blocks, hidden, pre_mix):
    for index, block in enumerate(blocks):
        hidden, pre_mix = pipeline._forward_block(
            reference, block, hidden, pre_mix, "sample", None, None
        )
    return hidden, pre_mix


@requires_official
def test_repeated_block_forwards_are_deterministic(tiny_reference, tiny_inputs):
    """The shared attention state is per sample and per run, never stale."""
    hidden, pre_mix = tiny_inputs
    first = _run(tiny_reference, tiny_reference.model.layers, hidden, pre_mix)
    second = _run(tiny_reference, tiny_reference.model.layers, hidden, pre_mix)
    for replay, initial in zip(second, first):
        assert torch.equal(replay, initial)


@requires_official
def test_samples_do_not_share_cached_attention_state(tiny_reference, tiny_inputs):
    """Interleaving another sample between a sample's layers does not change it."""
    hidden, pre_mix = tiny_inputs
    layers = tiny_reference.model.layers
    expected = _run(tiny_reference, layers[:3], hidden, pre_mix)

    states = {"a": (hidden, pre_mix), "b": (hidden * 2, pre_mix)}
    for block in layers[:3]:
        for key in ("a", "b"):
            states[key] = pipeline._forward_block(
                tiny_reference, block, *states[key], key, None, None
            )

    for produced, wanted in zip(states["a"], expected):
        assert _relative(produced, wanted) < 1e-6


@requires_official
def test_rotated_blocks_reproduce_the_original_stream(
    tiny_reference, tiny_inputs, rotations, monkeypatch
):
    # Exercise float equivalence. The streaming test covers the actual
    # reference forward, including its internal FP8/FP4 rounding.
    def identity(value, *_args, **_kwargs):
        return value

    monkeypatch.setattr(tiny_reference.module, "act_quant", identity)
    monkeypatch.setattr(tiny_reference.module, "fp4_act_quant", identity)
    stream, query = rotations
    dense = stream.to_dense()
    rotated = rotated_copy(tiny_reference, stream, query)
    hidden, pre_mix = tiny_inputs

    expected_hidden, expected_mix = _run(
        tiny_reference, tiny_reference.model.layers, hidden, pre_mix
    )
    rotated_input = torch.einsum("bshd,de->bshe", hidden, dense)
    actual_hidden, actual_mix = _run(
        rotated, rotated.model.layers, rotated_input, pre_mix
    )

    # The stream is compared after mapping back to the original basis. Every
    # block applies dozens of 32-point orthogonal transforms in FP32, so the
    # outputs agree to a few 1e-5 in relative terms (the exact figure depends
    # on the torch build), not bit-exactly.
    assert _relative(_to_original(actual_hidden, dense), expected_hidden) < 1e-4
    assert _relative(actual_mix, expected_mix) < 1e-4


@requires_official
def test_rotation_is_a_block_diagonal_orthogonal_matrix(rotations):
    stream, query = rotations
    dense = stream.to_dense()
    torch.testing.assert_close(
        dense @ dense.T, torch.eye(dense.shape[0]), atol=1e-6, rtol=1e-5
    )

    block = dense[: stream.block_size, : stream.block_size]
    repeats = dense.shape[0] // stream.block_size
    assert torch.count_nonzero(dense - torch.block_diag(*([block] * repeats))) == 0
    # The query rotation is shifted, so it is not a copy of the stream one.
    assert not torch.allclose(
        query.to_dense(),
        torch.block_diag(*([block] * (query.size // stream.block_size))),
    )


@requires_official
def test_folding_the_norm_gain_into_consumers_keeps_outputs(
    tiny_reference, tiny_inputs
):
    block = tiny_reference.model.layers[0]
    hidden, pre_mix = tiny_inputs
    with torch.no_grad():
        before = block.attn.wq_a(block.attn_norm(block.hc_pre(hidden, pre_mix)))
        transforms.fold_into(
            block.attn_norm.weight, [block.attn.wq_a.weight, block.attn.wkv.weight]
        )
        after = block.attn.wq_a(block.attn_norm(block.hc_pre(hidden, pre_mix)))
    torch.testing.assert_close(after, before, atol=1e-5, rtol=1e-4)
    assert torch.equal(block.attn_norm.weight, torch.ones_like(block.attn_norm.weight))


@requires_official
def test_hyper_connection_mixing_is_unchanged_after_rotation(
    tiny_reference, tiny_inputs, rotations
):
    """The mixing logits read the rotated stream through a rotated projection."""
    stream, _ = rotations
    dense = stream.to_dense()
    block = tiny_reference.model.layers[0]
    rotated = make_reference(tiny_reference.module).model.layers[0]
    rotated.load_state_dict(block.state_dict())
    hidden, _ = tiny_inputs

    with torch.no_grad():
        transforms.rotate_hyper_connections(rotated, stream)
        expected = block.hc_mixes(
            hidden, block.hc_attn_fn, block.hc_attn_scale, block.hc_attn_base
        )
        actual = rotated.hc_mixes(
            torch.einsum("bshd,de->bshe", hidden, dense),
            rotated.hc_attn_fn,
            rotated.hc_attn_scale,
            rotated.hc_attn_base,
        )
    for produced, wanted, name in zip(actual, expected, ("pre", "post", "comb")):
        torch.testing.assert_close(
            produced, wanted, atol=1e-5, rtol=1e-4, msg=lambda m: f"{name}: {m}"
        )


@requires_official
def test_engram_gate_uses_the_original_basis(tiny_reference, tiny_inputs, rotations):
    """The value is added in the rotated basis; the gate matches the unrotated model."""
    stream, _ = rotations
    dense = stream.to_dense()
    module = tiny_reference.module
    engram_args = module.ModelArgs(
        expert_dtype=None,
        engram_layer_ids=(2,),
        engram_num_embeddings=(2048,),
        engram_max_ngram_size=2,
        engram_vocab_size=100000,
        engram_n_heads=2,
        engram_head_dim=64,
        engram_compressed_vocab_size=992,
    )
    layout = module.EngramLayout.from_args(engram_args)
    # The official lookup returns BF16 rows, so the layer runs in BF16.
    engram = module.Engram(engram_args, 2, layout).float().to(torch.bfloat16)
    with torch.no_grad():
        engram.embed.weight.normal_(0.0, 1.0)
        engram.embed.scale.fill_(1.0)
        engram.wkv.weight.normal_(0.0, 0.05)

    hidden, _ = tiny_inputs
    generator = torch.Generator().manual_seed(3)
    hash_ids = torch.randint(
        0,
        2048,
        hidden.shape[:2] + (layout.max_ngram_size - 1, layout.n_heads),
        generator=generator,
    )
    with torch.no_grad():
        expected = engram(hidden, hash_ids, None)
        transforms.rotate_engram_value(engram, stream)
        rotated_hidden = torch.einsum("bshd,de->bshe", hidden, dense)
        actual = transforms.engram_forward(
            engram, rotated_hidden, hash_ids, transforms.inverse(stream)
        )

    assert _relative(_to_original(actual, dense), expected) < 2e-2


@requires_official
def test_head_embedding_and_main_proj_round_trip(tiny_reference, rotations):
    stream, _ = rotations
    dense = stream.to_dense()
    model = tiny_reference.model
    dim = tiny_reference.args.dim
    generator = torch.Generator().manual_seed(4)
    tokens = torch.randint(0, model.embed.weight.shape[0], (2, 6), generator=generator)
    targets = 3
    main_proj = torch.randn(dim, targets * dim, generator=generator)
    target_states = torch.randn(2, 4, targets, dim, generator=generator)

    with torch.no_grad():
        embedded = model.embed(tokens)
        logits = torch.einsum("bsd,dv->bsv", model.norm(embedded), model.head.weight.T)

        rotated_embedding = transforms.rotate_embedding(model.embed.weight, stream)
        rotated_head = transforms.rotate_head(
            model.head.weight, model.norm.weight, stream
        )
        rotated_logits = torch.einsum(
            "bsd,dv->bsv",
            torch.einsum("bsd,de->bse", model.norm(embedded), dense),
            rotated_head.T,
        )

        rotated_proj = transforms.rotate_main_proj(main_proj, stream)
        rotated_states = torch.einsum("bsnd,de->bsne", target_states, dense).reshape(
            2, 4, targets * dim
        )
        projected = torch.einsum(
            "bsk,ko->bso", target_states.reshape(2, 4, targets * dim), main_proj.T
        )
        rotated_projected = torch.einsum("bsk,ko->bso", rotated_states, rotated_proj.T)

    assert (
        _relative(
            rotated_embedding[tokens], torch.einsum("bsd,de->bse", embedded, dense)
        )
        < 1e-5
    )
    assert _relative(rotated_logits, logits) < 1e-5
    assert _relative(rotated_projected, projected) < 1e-5
