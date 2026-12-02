import json
import os

import pytest
import torch
from safetensors.torch import save_file

from llmcompressor.entrypoints.model_free.shard_bypass import (
    build_conversion_view,
    find_bypass_shards,
    merge_bypassed_shards,
    shard_tensor_sizes,
)

INDEX_NAME = "model.safetensors.index.json"
DENSE_SHARD = "model-00001-of-00002.safetensors"
ENGRAM_SHARD = "model-00002-of-00002.safetensors"


def _write_checkpoint(root: str, mixed: bool = False) -> dict[str, str]:
    """Two-shard checkpoint: a regular shard and an Engram shard."""
    dense = {"layers.0.attn.wq_a.weight": torch.randn(4, 8, dtype=torch.bfloat16)}
    engram = {
        "layers.1.engram.embed.weight": torch.randn(16, 8).to(torch.float8_e4m3fn),
        "layers.1.engram.wkv.weight": torch.randn(4, 8).to(torch.float8_e4m3fn),
        "layers.1.engram.q_weight": torch.randn(4),
    }
    if mixed:
        # Move a convertible tensor into the Engram shard to make it un-splittable.
        engram["layers.0.attn.wo_a.weight"] = dense.pop("layers.0.attn.wq_a.weight")

    save_file(dense, os.path.join(root, DENSE_SHARD))
    save_file(engram, os.path.join(root, ENGRAM_SHARD))
    weight_map = {name: DENSE_SHARD for name in dense}
    weight_map.update({name: ENGRAM_SHARD for name in engram})
    total = sum(
        sum(shard_tensor_sizes(os.path.join(root, shard)).values())
        for shard in (DENSE_SHARD, ENGRAM_SHARD)
    )
    with open(os.path.join(root, INDEX_NAME), "w") as file:
        json.dump({"metadata": {"total_size": total}, "weight_map": weight_map}, file)
    with open(os.path.join(root, "config.json"), "w") as file:
        json.dump({"architectures": ["FakeForCausalLM"]}, file)
    return weight_map


def test_shard_tensor_sizes_reads_payload_bytes(tmp_path):
    path = str(tmp_path / "tiny.safetensors")
    save_file(
        {
            "a": torch.zeros(4, 4, dtype=torch.bfloat16),
            "b": torch.zeros(3, dtype=torch.int64),
        },
        path,
    )
    assert shard_tensor_sizes(path) == {"a": 32, "b": 24}


def test_find_bypass_shards_selects_whole_shards(tmp_path):
    weight_map = _write_checkpoint(str(tmp_path))
    plan = find_bypass_shards(str(tmp_path), [r"\.engram\."])
    assert set(plan.bypassed_shards) == {ENGRAM_SHARD}
    assert set(plan.bypassed_tensors) == {
        name for name in weight_map if ".engram." in name
    }
    assert plan.index_name == INDEX_NAME


def test_find_bypass_shards_rejects_mixed_shards(tmp_path):
    _write_checkpoint(str(tmp_path), mixed=True)
    with pytest.raises(ValueError, match="mixes bypassed tensors"):
        find_bypass_shards(str(tmp_path), [r"\.engram\."])


def test_find_bypass_shards_requires_a_match(tmp_path):
    _write_checkpoint(str(tmp_path))
    with pytest.raises(ValueError, match="No tensor"):
        find_bypass_shards(str(tmp_path), [r"does-not-exist"])


def test_build_conversion_view_and_merge_bypassed_shards(tmp_path):
    _write_checkpoint(str(tmp_path))
    plan = find_bypass_shards(str(tmp_path), [r"\.engram\."])

    view = build_conversion_view(plan, str(tmp_path / "view"), link_mode="copy")
    with open(os.path.join(view, INDEX_NAME)) as file:
        view_index = json.load(file)
    assert all(".engram." not in name for name in view_index["weight_map"])
    kept = os.path.join(view, DENSE_SHARD)
    assert view_index["metadata"]["total_size"] == sum(
        shard_tensor_sizes(kept).values()
    )
    assert not os.path.exists(os.path.join(view, ENGRAM_SHARD))
    assert os.path.exists(os.path.join(view, "config.json"))

    # Simulate a conversion that rewrote the kept shard under the same name.
    output = str(tmp_path / "out")
    os.makedirs(output)
    save_file(
        {"layers.0.attn.wq_a.weight": torch.randn(4, 8, dtype=torch.bfloat16)},
        os.path.join(output, DENSE_SHARD),
    )
    with open(os.path.join(output, INDEX_NAME), "w") as file:
        json.dump(
            {
                "metadata": {"total_size": sum(shard_tensor_sizes(kept).values())},
                "weight_map": {"layers.0.attn.wq_a.weight": DENSE_SHARD},
            },
            file,
        )

    summary = merge_bypassed_shards(plan, output, link_mode="copy")
    assert summary["shards"] == 1 and summary["tensors"] == 3
    with open(os.path.join(output, INDEX_NAME)) as file:
        merged = json.load(file)
    assert set(merged["weight_map"]) == {
        "layers.0.attn.wq_a.weight",
        "layers.1.engram.embed.weight",
        "layers.1.engram.wkv.weight",
        "layers.1.engram.q_weight",
    }
    physical = sum(
        sum(shard_tensor_sizes(os.path.join(output, shard)).values())
        for shard in (DENSE_SHARD, ENGRAM_SHARD)
    )
    assert merged["metadata"]["total_size"] == physical == summary["total_size"]
    assert os.path.exists(os.path.join(output, ENGRAM_SHARD))


def test_merge_bypassed_shards_requires_converted_index(tmp_path):
    _write_checkpoint(str(tmp_path))
    plan = find_bypass_shards(str(tmp_path), [r"\.engram\."])
    with pytest.raises(FileNotFoundError):
        merge_bypassed_shards(plan, str(tmp_path / "missing"), link_mode="copy")


def test_build_conversion_view_symlinks_when_supported(tmp_path):
    _write_checkpoint(str(tmp_path))
    plan = find_bypass_shards(str(tmp_path), [r"\.engram\."])
    try:
        view = build_conversion_view(plan, str(tmp_path / "view"), link_mode="symlink")
    except OSError:
        pytest.skip("symlinks are not permitted on this filesystem")
    assert os.path.islink(os.path.join(view, "config.json"))
    # Rebuilding the view over the same directory is a no-op.
    assert (
        build_conversion_view(plan, str(tmp_path / "view"), link_mode="symlink") == view
    )


def test_build_conversion_view_rejects_conflicting_files(tmp_path):
    _write_checkpoint(str(tmp_path))
    plan = find_bypass_shards(str(tmp_path), [r"\.engram\."])
    view = str(tmp_path / "view")
    build_conversion_view(plan, view, link_mode="copy")
    with open(os.path.join(view, "config.json"), "w") as file:
        file.write("{}")
    with pytest.raises(FileExistsError):
        # The copied file no longer resolves to the source, so it is treated
        # as a conflict.
        build_conversion_view(plan, view, link_mode="copy")
