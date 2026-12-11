# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# This file is a part of the vllm-ascend project.
"""Fixtures: a tiny, random DeepSeek-V4.1-Flash reference model.

The reference implementation is not part of this repository. Tests that need it
read ``DSV41_OFFICIAL_INFERENCE_DIR``, a directory holding ``model.py``,
``engram.py`` and ``vision.py`` from the official checkpoint's ``inference/``
folder, and are skipped when the variable is unset.
"""

import os

import pytest
import torch

from llmcompressor.modeling.deepseek_v41 import reference_model, transforms
from llmcompressor.modeling.deepseek_v41.reference_model import ReferenceModel

OFFICIAL_INFERENCE_DIR = os.environ.get("DSV41_OFFICIAL_INFERENCE_DIR")

requires_official = pytest.mark.skipif(
    not OFFICIAL_INFERENCE_DIR,
    reason="set DSV41_OFFICIAL_INFERENCE_DIR to the checkpoint's inference/ folder",
)


def build_module():
    """The reference module with its linear classes replaced by ``torch.nn.Linear``."""
    module = reference_model.import_reference_module(OFFICIAL_INFERENCE_DIR)
    module.Linear = reference_model.CalibrationLinear
    module.ColumnParallelLinear = reference_model.CalibrationLinear
    module.RowParallelLinear = reference_model.CalibrationLinear
    return module


def randomize(model: torch.nn.Module) -> None:
    """Give the random model a finite, sane scale.

    The reference builds several parameters with ``torch.empty`` (attention
    sinks, mixing coefficients); uninitialized values are not finite.
    """
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if parameter.dtype != torch.float32:
                continue
            parameter.normal_(0.0, 0.02)
            if ("norm" in name and name.endswith("weight")) or name.endswith(
                ("q_weight", "k_weight")
            ):
                parameter.fill_(1.0)
            elif name.endswith("attn_sink"):
                parameter.zero_()


def make_reference(module, tokenizer=None, **model_args) -> ReferenceModel:
    """A random FP32 reference model wired to the per-sample shared runtime."""
    torch.manual_seed(0)
    previous_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        args = module.ModelArgs(expert_dtype=None, **model_args)
        model = module.Transformer(args, tokenizer=tokenizer).float()
    finally:
        torch.set_default_dtype(previous_dtype)
    randomize(model)
    model.eval()
    reference_model._materialize_buffers(model, module, args)
    reference = ReferenceModel(
        module=module, args=args, model=model, checkpoint=None, weight_map={}
    )
    module.shared_attn = reference.shared
    return reference


@pytest.fixture(scope="session")
def official_module():
    return build_module()


@pytest.fixture(scope="session")
def tiny_reference(official_module):
    return make_reference(official_module)


@pytest.fixture(scope="session")
def tiny_inputs(tiny_reference):
    """A random residual stream and identity mixing weights for every sample."""
    torch.manual_seed(1)
    args = tiny_reference.args
    hidden = torch.randn(1, 32, args.hc_mult, args.dim)
    pre_mix = torch.zeros(1, 32, args.hc_mult)
    pre_mix[..., 0] = 1.0
    return hidden, pre_mix


@pytest.fixture(scope="session")
def rotations(tiny_reference):
    args = tiny_reference.args
    return (
        transforms.make_stream_rotation(args.dim),
        transforms.make_query_rotation(args.q_lora_rank),
    )


def rotated_copy(reference: ReferenceModel, stream, query) -> ReferenceModel:
    """A rebuild of ``reference`` with every block, embedding and head rotated.

    The final norm's gain is folded into the head and reset, exactly as the
    export does.
    """
    # ``make_reference`` is seeded, so a rebuild reproduces the same weights.
    # The reference module's ``shared_attn`` global is one runtime; both models
    # must use it.
    rotated = make_reference(reference.module)
    rotated.shared = reference.shared
    reference.module.shared_attn = reference.shared
    with torch.no_grad():
        for block in rotated.model.layers:
            transforms.rotate_block(block, stream, query)
        rotated.model.embed.weight.copy_(
            transforms.rotate_embedding(rotated.model.embed.weight, stream)
        )
        rotated.model.head.weight.copy_(
            transforms.rotate_head(
                rotated.model.head.weight, rotated.model.norm.weight, stream
            )
        )
        rotated.model.norm.weight.fill_(1.0)
    return rotated
