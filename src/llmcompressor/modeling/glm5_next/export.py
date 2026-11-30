"""GLM5Next CT export compatibility and quantization scope validation."""

import json
import re
from collections import Counter
from pathlib import Path

from llmcompressor.modeling.glm5_next.model import mtp_count

_PROJECTION = re.compile(
    r"^(?:model\.language_model|language_model\.model)\.layers\.(\d+)\.mlp\."
    r"(?:(experts\.\d+|shared_experts)\.)?(gate|up|down)_proj$"
)
_FLOAT = {"BF16", "F16", "F32", "F64"}


def _family(stem):
    kind = _PROJECTION.fullmatch(stem)[2]
    if kind is None:
        return "dense"
    return "shared" if kind == "shared_experts" else "routed"


def _aliases(name):
    hf = name.replace("language_model.model.", "model.language_model.", 1)
    return (
        hf,
        hf.replace("model.language_model.", "language_model.model.", 1),
        hf.replace("model.language_model.", "model.", 1),
    )


def _matches(name, targets):
    return any(
        re.match(target[3:], name) if target.startswith("re:") else target == name
        for target in targets
    )


def _metadata(folder):
    from safetensors import safe_open

    index_path = folder / "model.safetensors.index.json"
    index = None
    if index_path.exists():
        index = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        shards = sorted({folder / shard for shard in index.values()})
    else:
        shards = sorted(folder.glob("*.safetensors"))
    if not shards:
        raise ValueError("No safetensors checkpoint found")
    tensors = {}
    for shard in shards:
        with safe_open(shard, framework="pt", device="cpu") as handle:
            for name in handle.keys():
                if name in tensors:
                    raise ValueError(f"Duplicate checkpoint key: {name}")
                if index is not None and index.get(name) != shard.name:
                    raise ValueError(f"Index/shard mismatch: {name}")
                view = handle.get_slice(name)
                tensors[name] = (view.get_dtype(), tuple(view.get_shape()))
    if index is not None and set(index) != set(tensors):
        raise ValueError("Safetensors index and shard keys differ")
    return tensors


def _check_scheme(group, bits):
    weight = group.get("weights") or {}
    activation = group.get("input_activations") or {}
    expected_format = "pack-quantized" if bits == 4 else "int-quantized"
    if not (
        group.get("format") == expected_format
        and weight.get("num_bits") == bits
        and weight.get("type") == activation.get("type") == "int"
        and weight.get("strategy") == "channel"
        and weight.get("symmetric", True)
        and not weight.get("dynamic", False)
        and activation.get("num_bits") == 8
        and activation.get("strategy") == "token"
        and activation.get("symmetric", True)
        and activation.get("dynamic") is True
    ):
        raise ValueError(f"Expected per-channel INT{bits}/dynamic-token INT8")


def _projections(tensors, num_layers):
    projections = {}
    for name, metadata in tensors.items():
        stem, _, suffix = name.rpartition(".")
        match = _PROJECTION.fullmatch(stem)
        if match is None:
            if suffix in {
                "weight_packed",
                "weight_shape",
                "weight_scale",
                "weight_scale_inv",
            } or (suffix == "weight" and metadata[0] not in _FLOAT):
                raise ValueError(f"This repair requires MLP-only quantization: {name}")
            continue
        if int(match[1]) >= num_layers:
            if suffix != "weight" or metadata[0] not in _FLOAT:
                raise ValueError(
                    f"This backbone-only recipe requires floating MTP: {name}"
                )
            continue
        if suffix in {"weight", "weight_packed", "weight_shape", "weight_scale"}:
            projections.setdefault(stem, {})[suffix] = metadata
    counts = Counter()
    for stem, entries in projections.items():
        family = _family(stem)
        dtype = "I32" if family == "routed" else "I8"
        data_key = "weight_packed" if family == "routed" else "weight"
        data = entries.get(data_key)
        scale = entries.get("weight_scale")
        if data is None or data[0] != dtype or len(data[1]) != 2:
            raise ValueError(f"Missing/invalid {dtype} {data_key}: {stem}")
        if scale is None or scale[0] not in _FLOAT or scale[1] != (data[1][0], 1):
            raise ValueError(f"Missing/invalid per-channel weight_scale: {stem}")
        if family == "routed" and (
            entries.get("weight_shape") != ("I64", (2,)) or "weight" in entries
        ):
            raise ValueError(
                f"Expected packed-only routed weights with shape metadata: {stem}"
            )
        counts[family] += 1
    if not projections or not counts["routed"]:
        raise ValueError("No backbone routed packed projections found")
    return projections, counts


def audit_config(folder):
    """Read-only check of this recipe's saved tensors and HF/serving targets."""
    folder = Path(folder)
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    quantization = config["quantization_config"]
    if (
        quantization.get("quant_method") != "compressed-tensors"
        or quantization.get("format") != "mixed-precision"
    ):
        raise ValueError("Expected a mixed-precision compressed-tensors checkpoint")
    text = config.get("text_config", config)
    num_layers = text["num_hidden_layers"] + (
        text.get("num_nextn_predict_layers", 0) or 0
    )
    tensors = _metadata(folder)
    projections, counts = _projections(tensors, num_layers)
    groups = list(quantization["config_groups"].values())
    for name in tensors:
        stem, _, suffix = name.rpartition(".")
        match = _PROJECTION.fullmatch(stem)
        if match and int(match[1]) >= num_layers and suffix == "weight":
            for alias in _aliases(stem):
                if not _matches(alias, quantization.get("ignore", [])) and any(
                    _matches(alias, group["targets"]) for group in groups
                ):
                    raise ValueError(f"Floating MTP projection is targeted: {alias}")
    for stem in projections:
        bits = 4 if ".experts." in stem else 8
        for alias in _aliases(stem):
            if _matches(alias, quantization.get("ignore", [])):
                raise ValueError(f"Quantized checkpoint projection is ignored: {alias}")
            matched = [g for g in groups if _matches(alias, g["targets"])]
            if len(matched) != 1:
                raise ValueError(
                    f"Expected one target match, got {len(matched)}: {alias}"
                )
            _check_scheme(matched[0], bits)
    return dict(
        projections=dict(counts),
        projection_names=frozenset(_aliases(stem)[0] for stem in projections),
    )


def validate_export(output, scope):
    audit = audit_config(output)
    if (
        any(
            audit["projections"].get(name, 0) != count
            for name, count in scope["projection_counts"].items()
        )
        or audit["projection_names"] != scope["projection_names"]
    ):
        raise ValueError("Exported MLP scope differs from the validated source scope")
    return audit


def finalize_export(output, scope):
    path = output / "config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    config["architectures"] = ["Glm5NextForConditionalGeneration"]
    config["quantization_config"]["config_groups"] = scope["config_groups"]
    if scope["mtp"]:
        config["quantization_config"]["is_rot_used"] = True
    path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return validate_export(output, scope)


def quantized_modules(model, groups):
    import torch

    patterns = [re.compile(t[3:]) for g in groups.values() for t in g["targets"]]
    modules = {
        name: module
        for name, module in model.named_modules()
        if any(p.fullmatch(name) for p in patterns)
    }
    if not modules or not any(".experts." in name for name in modules):
        raise ValueError("No linearized GLM backbone experts matched the recipe")
    if any(not isinstance(module, torch.nn.Linear) for module in modules.values()):
        raise ValueError("Quantized targets must be per-expert 2D Linear modules")
    return modules


def expected_mlp_projections(config):
    """Derive the complete backbone scope independently of regex matching."""
    text = config.get("text_config", config)
    if not isinstance(text, dict):
        raise ValueError("Expected a GLM text config")
    layers = text.get("num_hidden_layers")
    types = text.get("mlp_layer_types")
    if (
        not isinstance(layers, int)
        or isinstance(layers, bool)
        or layers < 1
        or not isinstance(types, (list, tuple))
        or len(types) != layers
        or any(kind not in ("dense", "sparse") for kind in types)
    ):
        raise ValueError("Expected one dense/sparse mlp_layer_types entry per layer")
    experts, shared = text.get("n_routed_experts"), text.get("n_shared_experts")
    from types import SimpleNamespace

    types = [*types, *(["sparse"] * mtp_count(SimpleNamespace(**text)))]
    if "sparse" in types and any(
        not isinstance(value, int) or isinstance(value, bool) or value < 1
        for value in (experts, shared)
    ):
        raise ValueError("Sparse GLM layers require positive routed/shared counts")
    expected = {}
    for index, kind in enumerate(types):
        prefix = f"model.language_model.layers.{index}.mlp"
        stems = (
            [(prefix, "dense")]
            if kind == "dense"
            else [
                *[(f"{prefix}.experts.{i}", "routed") for i in range(experts)],
                (f"{prefix}.shared_experts", "shared"),
            ]
        )
        for stem, family in stems:
            for projection in ("gate", "up", "down"):
                expected[f"{stem}.{projection}_proj"] = family
    return expected


def validate_source(model, groups):
    """Check the expected MLP projections before the first transform mutates them."""
    from compressed_tensors.offload import OffloadCache

    if any(getattr(m, "quantization_scheme", None) for m in model.modules()):
        raise ValueError("Start from an unquantized floating model")
    expected = expected_mlp_projections(model.config.to_dict())
    modules = quantized_modules(model, groups)
    missing, extra = (
        sorted(expected.keys() - modules.keys()),
        sorted(modules.keys() - expected.keys()),
    )
    if missing or extra:
        raise ValueError(
            f"Incomplete MLP scope: missing={missing[:5]}, extra={extra[:5]}"
        )
    with OffloadCache.disable_onloading():
        for name, module in modules.items():
            if module.weight.ndim != 2 or not module.weight.is_floating_point():
                raise ValueError(f"Expected floating 2D source projection: {name}")
    return dict(
        projection_counts={
            family: sum(f == family for f in expected.values()) for family in groups
        },
        projection_names=frozenset(expected),
        config_groups=groups,
        mtp=bool(mtp_count(model.config.get_text_config())),
    )
