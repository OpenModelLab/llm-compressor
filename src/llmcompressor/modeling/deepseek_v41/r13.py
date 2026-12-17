# SPDX-License-Identifier: Apache-2.0
"""Build r13 from r12 and the original DeepSeek V4.1 checkpoint on CPU.

Run with python -m llmcompressor.modeling.deepseek_v41.r13 --help.
Unchanged weight shards are hard links. Treat both checkpoints as immutable.
"""

import argparse
import json
import os
import shutil
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from . import export, reference_model, transforms

INDEX = "model.safetensors.index.json"
REPORT = "calibration_report.json"


def _read(directory, name):
    return json.loads((directory / name).read_text())


def _shards(directory, mapping):
    """Check index membership and account for payload bytes without reading data."""
    shards = defaultdict(set)
    for key, name in mapping.items():
        if Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError(f"Invalid shard name: {name}")
        shards[name].add(key)
    total = 0
    for name, keys in shards.items():
        path = directory / name
        if path.is_symlink():
            raise ValueError(f"Expected a regular shard: {path}")
        with safe_open(path, framework="pt") as f:
            if set(f.keys()) != keys:
                raise ValueError(f"Index mismatch: {name}")
        with path.open("rb") as f:
            total += path.stat().st_size - 8 - int.from_bytes(f.read(8), "little")
    return shards, total


def _int8(source, module, gain, stream, scope):
    weight = reference_model.decode_checkpoint_tensor(source, module + ".weight")
    weight = weight.to(torch.bfloat16)
    if module.endswith(".w2"):
        weight = transforms.left_rotate(weight, stream).contiguous()
    else:
        # The decoder may return a view backed by the source checkpoint.
        weight = weight.clone()
        transforms.fold_into(gain.clone(), [weight])
        weight = transforms.right_rotate(weight, stream)
    return export.quantized_state(module, weight, scope.scheme_for(module))


@torch.no_grad()
def build(model: Path, base: Path, output: Path, *, layer=38, previous=(15, 39)):
    """Replace only one layer's routed projections, retaining all other tensors."""
    model, base, output = model.resolve(), base.resolve(), output.absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if any(output.resolve().is_relative_to(p) for p in (base, model)):
        raise ValueError("Output must be outside both source checkpoints")
    report = _read(base, REPORT)
    options = report["options"]
    config = _read(base, "config.json")
    index = _read(base, INDEX)
    mapping = index["weight_map"]
    args = _read(model, "inference/config.json")
    source_config = _read(model, "config.json")
    if any(
        config.get(k) != v
        for k, v in source_config.items()
        if k not in ("quantization_config", "engram_rotation_config")
    ):
        raise ValueError("Source model config differs from r12")
    old = tuple(options["expert_int8_layers"])
    if (
        sorted(old) != sorted(previous)
        or layer in old
        or not 0 <= layer < args["n_layers"]
    ):
        raise ValueError("Unexpected r12 INT8 layers or invalid target layer")
    if (
        len(report["layers"]) != args["n_layers"]
        or report["layers"][layer]["layer"] != layer
    ):
        raise ValueError("Inconsistent r12 layer report")
    original = export.QuantScope(options["expert_step"], old)
    if config["quantization_config"] != json.loads(
        json.dumps(original.quantization_config())
    ):
        raise ValueError("Unexpected r12 quantization config")
    stream = transforms.make_stream_rotation(args["dim"])
    rotation = base / export.ROTATION_FILE
    if not torch.equal(load_file(rotation)["global_rotation"], stream.to_dense()):
        raise ValueError("Incompatible r12 rotation")
    source = SimpleNamespace(
        checkpoint=model,
        weight_map=_read(model, INDEX)["weight_map"],
        software_mxfp=True,
    )
    gain = reference_model.decode_checkpoint_tensor(
        source, f"layers.{layer}.ffn_norm.weight"
    ).bfloat16()
    prefix = f"layers.{layer}.ffn.experts."
    modules = {
        f"{prefix}{i}.w{j}" for i in range(args["n_routed_experts"]) for j in (1, 2, 3)
    }
    packed = {
        m + "." + suffix
        for m in modules
        for suffix in ("weight_packed", "weight_shape", "weight_scale")
    }
    if packed != {k for k in mapping if k.startswith(prefix)}:
        raise ValueError("Incomplete or unexpected r12 expert tensors")
    shards, total = _shards(base, mapping)
    if total != index["metadata"]["total_size"]:
        raise ValueError("Inconsistent r12 payload size")
    selected = sorted((*old, layer))
    scope = export.QuantScope(options["expert_step"], tuple(selected))
    updated = {k: v for k, v in mapping.items() if k not in packed}
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.parent.stat().st_dev != base.stat().st_dev:
        raise ValueError("Hard links require the same filesystem as r12")
    with TemporaryDirectory(dir=output.parent, prefix=".r13-") as tmp:
        dest = Path(tmp)
        for name, keys in shards.items():
            if keys.isdisjoint(packed):
                os.link(base / name, dest / name)
                continue
            print(f"Rebuilding {name}", flush=True)
            with safe_open(base / name, framework="pt") as f:
                tensors = {k: f.get_tensor(k) for k in keys - packed}
                for key in sorted(keys & packed):
                    # Codes, scale and shape may be split across adjacent shards.
                    if key.endswith(".weight_packed"):
                        module = key.removesuffix(".weight_packed")
                        state = _int8(source, module, gain, stream, scope)
                        weight = state[module + ".weight"]
                        shape = (args["moe_inter_dim"], args["dim"])
                        if module.endswith(".w2"):
                            shape = shape[::-1]
                        if weight.dtype != torch.int8 or weight.shape != shape:
                            raise ValueError(f"Invalid INT8 projection: {module}")
                        tensors.update(state)
                        updated.update(dict.fromkeys(state, name))
                if tensors:
                    save_file(tensors, dest / name, metadata=f.metadata())
                del tensors
        expected = {
            m + "." + suffix for m in modules for suffix in ("weight", "weight_scale")
        }
        if expected != {k for k in updated if k.startswith(prefix)}:
            raise ValueError("Incomplete INT8 export")
        _, size = _shards(dest, updated)
        index["weight_map"] = updated
        index["metadata"]["total_size"] = size
        config["quantization_config"] = scope.quantization_config()
        options["expert_int8_layers"] = selected
        record = report["layers"][layer]
        record.update(
            experts_smoothed=0,
            expert_alpha=[None] * args["n_routed_experts"],
            expert_rerank=[None] * args["n_routed_experts"]
            if options["expert_search"] == "full"
            else [],
        )
        report["partial_requantization"] = {
            "base": str(base),
            "model": str(model),
            "layer": layer,
            "device": "cpu",
            "calibration": "inherited",
        }
        for path in base.iterdir():
            if (
                path.name not in (INDEX, REPORT, "config.json")
                and path.is_file()
                and path.suffix in (".json", ".jinja", ".txt", ".model", ".tiktoken")
            ):
                shutil.copyfile(path, dest / path.name)
        (dest / export.ROTATION_FILE).parent.mkdir()
        shutil.copyfile(rotation, dest / export.ROTATION_FILE)
        for name, data in (("config.json", config), (REPORT, report), (INDEX, index)):
            (dest / name).write_text(json.dumps(data, indent=2) + "\n")
        dest.rename(output)
    print(f"Published {output}: {len(modules)} W8A8 projections in layer {layer}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", type=Path, required=True, help="Original 1017 checkpoint"
    )
    parser.add_argument(
        "--r12", type=Path, required=True, help="Completed r12 with L15/L39 W8A8"
    )
    parser.add_argument(
        "--save-dir", type=Path, required=True, help="New sibling directory for r13"
    )
    args = parser.parse_args()
    build(args.model, args.r12, args.save_dir)
