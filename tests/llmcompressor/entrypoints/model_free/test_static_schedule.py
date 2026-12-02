import json
import os

import pytest
import torch
from compressed_tensors.entrypoints.convert import convert_checkpoint
from compressed_tensors.quantization import (
    QuantizationConfig,
    QuantizationStatus,
    preset_name_to_scheme,
)
from safetensors.torch import load_file, save_file

from llmcompressor.entrypoints.model_free import ModelFreePtqConverter
from llmcompressor.entrypoints.model_free.static_schedule import (
    convert_checkpoint_static,
    is_static_schedule_device,
)

TENSORS = {
    "model.layers.0.mlp.gate_proj.weight": "model-00001-of-00002.safetensors",
    "model.layers.0.mlp.down_proj.weight": "model-00002-of-00002.safetensors",
}


def _write_checkpoint(root: str) -> None:
    os.makedirs(root)
    for name, shard in TENSORS.items():
        path = os.path.join(root, shard)
        if not os.path.exists(path):
            save_file({name: torch.randn(8, 64)}, path)
    with open(os.path.join(root, "model.safetensors.index.json"), "w") as file:
        json.dump({"metadata": {"total_size": 256}, "weight_map": TENSORS}, file)
    with open(os.path.join(root, "config.json"), "w") as file:
        json.dump({"architectures": ["FakeForCausalLM"]}, file)


def _converter() -> ModelFreePtqConverter:
    scheme = preset_name_to_scheme("MXFP8", targets=["Linear"])
    scheme.format = "mxfp8-quantized"
    config = QuantizationConfig(
        config_groups={"dense": scheme},
        quantization_status=QuantizationStatus.INITIALIZED,
    )
    return ModelFreePtqConverter(config, weight_names=list(TENSORS))


def test_static_schedule_detects_npu_but_not_cpu_or_gpu():
    assert is_static_schedule_device("npu:0")
    assert is_static_schedule_device(torch.device("npu:3"))
    assert not is_static_schedule_device("cpu")
    assert not is_static_schedule_device("cuda:0")


def test_convert_checkpoint_static_matches_compressed_tensors_output(tmp_path):
    source, reference, static = (
        str(tmp_path / name) for name in ("source", "reference", "static")
    )
    _write_checkpoint(source)

    convert_checkpoint(source, reference, _converter(), max_workers=1, device="cpu")
    # Two "devices" (both CPU) exercise the round-robin distribution and the
    # per-device worker accounting without needing an accelerator.
    convert_checkpoint_static(
        source, static, [_converter()], ["cpu", "cpu"], max_workers_per_device=2
    )

    with open(os.path.join(reference, "model.safetensors.index.json")) as file:
        expected_index = json.load(file)
    with open(os.path.join(static, "model.safetensors.index.json")) as file:
        assert json.load(file) == expected_index

    for name, shard in expected_index["weight_map"].items():
        assert torch.equal(
            load_file(f"{static}/{shard}")[name],
            load_file(f"{reference}/{shard}")[name],
        )

    with open(os.path.join(reference, "config.json")) as file:
        expected_config = json.load(file)
    with open(os.path.join(static, "config.json")) as file:
        assert json.load(file) == expected_config


def test_convert_checkpoint_static_validates_arguments(tmp_path):
    out = str(tmp_path / "out")
    with pytest.raises(ValueError):
        convert_checkpoint_static(str(tmp_path), out, [_converter()], [])
    with pytest.raises(ValueError):
        convert_checkpoint_static(
            str(tmp_path), out, [_converter()], ["cpu"], max_workers_per_device=0
        )
