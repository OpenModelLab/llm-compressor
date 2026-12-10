# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# This file is a part of the vllm-ascend project.
"""End-to-end run of the streaming pipeline on a tiny on-disk checkpoint.

The checkpoint is written from the random tiny reference model in the layout
of the official release: attention and FFN linear weights are FP8 with E8M0
block scales, everything else is BF16. That exercises the same decode path the
real checkpoint takes.
"""

import dataclasses
import json
import shutil
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from llmcompressor.modeling.deepseek_v41 import pipeline, reference_model

from .conftest import OFFICIAL_INFERENCE_DIR, requires_official

LINEAR_PREFIXES = (".attn.", ".ffn.")


def _write_tiny_checkpoint(directory: Path, reference) -> Path:
    """Write ``config.json``, ``inference/`` and one sharded safetensors file."""
    checkpoint = directory / "checkpoint"
    (checkpoint / "inference").mkdir(parents=True)
    for name in ("model.py", "engram.py", "vision.py"):
        shutil.copy(
            Path(OFFICIAL_INFERENCE_DIR) / name, checkpoint / "inference" / name
        )
    config = dataclasses.asdict(reference.args)
    (checkpoint / "inference" / "config.json").write_text(json.dumps(config))
    (checkpoint / "config.json").write_text(
        json.dumps({"model_type": "deepseek_v41", "architectures": ["X"]})
    )

    tensors = {}
    for name, parameter in reference.model.named_parameters():
        value = parameter.detach().to(torch.bfloat16)
        is_linear = (
            name.endswith(".weight")
            and value.ndim == 2
            and any(prefix in name for prefix in LINEAR_PREFIXES)
        )
        if is_linear and value.shape[0] % 32 == 0 and value.shape[1] % 32 == 0:
            # E4M3 codes with an E8M0 block scale of exactly one (biased exponent 127).
            tensors[name] = value.to(torch.float8_e4m3fn)
            scales = torch.full(
                ((value.shape[0] + 31) // 32, (value.shape[1] + 31) // 32),
                127,
                dtype=torch.uint8,
            )
            tensors[name[: -len(".weight")] + ".scale"] = scales.view(
                torch.float8_e8m0fnu
            )
        else:
            tensors[name] = value
    save_file(tensors, str(checkpoint / "model.safetensors"), metadata={"format": "pt"})
    weight_map = {name: "model.safetensors" for name in tensors}
    (checkpoint / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )
    return checkpoint


def _load(save_dir: Path):
    index = json.loads((save_dir / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    tensors = {}
    for shard in sorted(set(index.values())):
        with safe_open(save_dir / shard, framework="pt", device="cpu") as file:
            for name in file.keys():
                tensors[name] = file.get_tensor(name)
    return tensors


@pytest.fixture(scope="module")
def tiny_run(tmp_path_factory, official_module):
    from .conftest import make_reference

    directory = tmp_path_factory.mktemp("dsv41_pipeline")
    source = make_reference(official_module)
    checkpoint = _write_tiny_checkpoint(directory, source)
    reference = reference_model.build_reference_model(checkpoint, max_seq_len=64)
    generator = torch.Generator().manual_seed(5)
    calibration_ids = [
        torch.randint(0, reference.args.vocab_size, (length,), generator=generator)
        for length in (24, 40)
    ]
    save_dir = directory / "out"
    report = pipeline.run_pipeline(
        reference, calibration_ids, save_dir, pipeline.PipelineOptions(device="cpu")
    )
    return reference, save_dir, report


@requires_official
def test_reference_model_hydrates_from_the_checkpoint(
    tmp_path_factory, official_module
):
    from .conftest import make_reference

    directory = tmp_path_factory.mktemp("dsv41_hydrate")
    source = make_reference(official_module)
    checkpoint = _write_tiny_checkpoint(directory, source)
    reference = reference_model.build_reference_model(checkpoint)

    reference_model.hydrate_module(reference, reference.model.layers[0])

    # The calibration model is BF16, like the reference recipe.
    assert reference.model.layers[0].attn.wq_a.weight.dtype == torch.bfloat16
    assert reference.model.layers[1].attn.wq_a.weight.device.type == "meta"
    torch.testing.assert_close(
        reference.model.layers[0].attn.wq_a.weight,
        source.model.layers[0]
        .attn.wq_a.weight.to(torch.bfloat16)
        .to(torch.float8_e4m3fn)
        .to(torch.bfloat16),
        rtol=0,
        atol=0,
    )
    reference_model.offload_module(reference.model.layers[0])
    assert reference.model.layers[0].attn.wq_a.weight.device.type == "meta"


@requires_official
def test_pipeline_writes_quantized_and_float_tensors_in_the_checkpoint_namespace(
    tiny_run,
):
    reference, save_dir, _ = tiny_run
    tensors = _load(save_dir)
    args = reference.args
    expert = "layers.1.ffn.experts.0.w1"

    assert tensors[f"{expert}.weight"].dtype == torch.int8
    assert tensors[f"{expert}.weight"].shape == (args.moe_inter_dim, args.dim)
    # Two's-complement INT4 codes stored one per byte.
    codes = tensors[f"{expert}.weight"]
    assert codes.min() >= -8 and codes.max() <= 7
    assert tensors[f"{expert}.weight_scale"].shape == (args.moe_inter_dim, 1)

    query = "layers.1.attn.wq_b"
    assert tensors[f"{query}.weight"].dtype == torch.int8
    assert tensors[f"{query}.weight_scale"].shape == (args.n_heads * args.head_dim, 1)

    # Everything else stays float, in the dtype of the reference recipe.
    assert tensors["layers.1.attn.wq_a.weight"].dtype == torch.bfloat16
    assert tensors["layers.1.ffn.gate.weight"].dtype == torch.bfloat16
    assert tensors["layers.1.hc_attn_fn"].dtype == torch.float32
    assert tensors["layers.1.attn.attn_sink"].dtype == torch.float32
    assert "layers.1.attn_norm.weight" in tensors
    assert not any(name.endswith(".scale") for name in tensors)


@requires_official
def test_pipeline_exports_rotation_and_draft_copies(tiny_run):
    reference, save_dir, _ = tiny_run
    args = reference.args
    tensors = _load(save_dir)
    config = json.loads((save_dir / "config.json").read_text())

    with safe_open(
        save_dir / "optional" / "quarot.safetensors", framework="pt"
    ) as file:
        rotation = file.get_tensor("global_rotation")
    assert rotation.shape == (args.dim, args.dim) and rotation.dtype == torch.float32
    torch.testing.assert_close(
        rotation @ rotation.T, torch.eye(args.dim), atol=1e-5, rtol=1e-5
    )
    assert config["engram_rotation_config"]["value_basis"] == "quarot_global"

    # The draft reads unrotated copies; the backbone embedding is rotated.
    assert tensors["mtp.0.embed.weight"].shape == tensors["embed.weight"].shape
    assert (
        tensors[f"mtp.{args.n_mtp_layers - 1}.head.weight"].shape
        == tensors["head.weight"].shape
    )
    assert not torch.equal(tensors["mtp.0.embed.weight"], tensors["embed.weight"])
    assert "norm.weight" not in tensors

    quantization = config["quantization_config"]
    assert quantization["quant_method"] == "compressed-tensors"
    assert quantization["format"] == "int-quantized"
    assert set(quantization["config_groups"]) == {"routed_experts", "w8a8"}
    assert quantization["config_groups"]["routed_experts"]["weights"]["num_bits"] == 4
    assert quantization["config_groups"]["w8a8"]["weights"]["num_bits"] == 8
    assert config["model_type"] == "deepseek_v41"


@requires_official
def test_pipeline_reports_the_smoothing_results(tiny_run):
    _, save_dir, report = tiny_run
    saved = json.loads((save_dir / "calibration_report.json").read_text())

    assert saved == report
    assert len(report["layers"]) == 5
    for layer in report["layers"]:
        smoothed = [alpha for alpha in layer["expert_alpha"] if alpha is not None]
        # Experts without a calibration token are reported as null and skipped.
        assert 0 < len(smoothed) == layer["experts_smoothed"] <= 8
        assert len(layer["expert_alpha"]) == 8
        assert all(0.0 <= alpha <= 1.0 for alpha in smoothed)
        assert 0.0 <= layer["attn_norm"]["alpha"] <= 1.0
        assert 0.0 <= layer["query_norm"]["beta"] <= 1.0


@requires_official
def test_pipeline_can_skip_rotation_and_smoothing(tmp_path_factory, official_module):
    from .conftest import make_reference

    directory = tmp_path_factory.mktemp("dsv41_plain")
    checkpoint = _write_tiny_checkpoint(directory, make_reference(official_module))
    reference = reference_model.build_reference_model(checkpoint)
    save_dir = directory / "out"
    options = pipeline.PipelineOptions(
        device="cpu", rotate=False, smooth_experts=False, smooth_norms=False
    )

    report = pipeline.run_pipeline(reference, [torch.arange(8)], save_dir, options)

    assert report["layers"] == []
    assert not (save_dir / "optional").exists()
    assert "engram_rotation_config" not in json.loads(
        (save_dir / "config.json").read_text()
    )
    tensors = _load(save_dir)
    # Without rotation the draft shares the backbone embedding and head values.
    assert torch.equal(tensors["mtp.0.embed.weight"], tensors["embed.weight"])
    with pytest.raises(FileExistsError):
        pipeline.run_pipeline(reference, [torch.arange(8)], save_dir, options)
