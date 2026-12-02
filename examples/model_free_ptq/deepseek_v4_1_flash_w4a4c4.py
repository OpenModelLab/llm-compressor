"""
DeepSeek-V4.1-Flash (official MXFP release) -> W4A4 / W8A8 MXFP checkpoint.

The official ``DeepSeek-V4.1-Flash-1017`` checkpoint stores routed experts as
MXFP4 (E2M1 + E8M0/32) and dense weights as MXFP8 (E4M3 + E8M0/32x32) with
*FP8* dynamic activations. This example decodes those weights and re-quantizes
them with compressed-tensors microscale schemes so that vLLM-Ascend runs the
experts with MXFP4 *activations* as well (``W4A4_MXFP4``), while attention and
shared experts keep ``W8A8_MXFP8``. The quantization scope mirrors the
msmodelslim ``dsv41_w4a4c4_a5`` recipe.

Decoding MXFP4 is exact, so the exported expert codes and scales are identical
to the official ones; only the declared activation precision changes.

The two Engram lookup tables (~95 GiB each) must stay byte-identical and do
not fit on a single device, so their shards are bypassed: they are excluded
from the conversion view and merged back into the output afterwards.

Device: the conversion runs on NPU by default, one shard at a time per device.
Before touching the full checkpoint, a device-parity check re-quantizes a few
official tensors on both the CPU and every target device and requires
byte-identical results; the run aborts on any difference. Set ``DEVICE`` to
``"cpu"`` for the reference (IO-bound, ~2 h on NFS) path. Export
``ASCEND_RT_VISIBLE_DEVICES`` to select the physical cards, e.g. ``0,1`` with
``DEVICE="npu:0,npu:1"``.

Run inside an Ascend container (torch_npu must match the driver/CANN):
    python examples/model_free_ptq/deepseek_v4_1_flash_w4a4c4.py
"""

import json
import os
import re

import torch
from compressed_tensors.compressors import compress_module
from compressed_tensors.quantization import (
    QuantizationConfig,
    QuantizationScheme,
    QuantizationStatus,
    preset_name_to_scheme,
)
from safetensors import safe_open

from llmcompressor import model_free_ptq
from llmcompressor.entrypoints.model_free import (
    MXFPDequantizer,
    build_conversion_view,
    find_bypass_shards,
    merge_bypassed_shards,
)
from llmcompressor.entrypoints.model_free.lifecycle import (
    calibrate_weight,
    initialize_quantized_linear,
)

_FLOAT8_DTYPES = (torch.float8_e4m3fn, torch.float8_e8m0fnu)

# Official MXFP checkpoint (quant_method: fp8, scale_fmt: ue8m0, expert_dtype: fp4).
MODEL_PATH = "/mnt/weight/DeepSeek-V4.1-Flash-1017"
SAVE_DIR = "/mnt/weight/DeepSeek-V4.1-Flash-1017-w4a4c4-llmc"
# Scratch directory holding the shard-excluded view (symlinks only).
VIEW_DIR = SAVE_DIR + "-conversion-view"
# Comma-separated torch devices. Each shard is converted on one device; with
# several devices the shards are distributed by free memory.
DEVICE = os.environ.get("DSV41_DEVICE", "npu:0")
# Concurrent shard jobs per device. One expert shard decodes to ~40 GiB of
# bf16 on the device before re-packing, so keep this at 1 on 96 GB cards.
MAX_WORKERS = int(os.environ.get("DSV41_MAX_WORKERS", "1"))
# Skip the CPU-vs-device parity check (not recommended).
SKIP_PARITY_CHECK = os.environ.get("DSV41_SKIP_PARITY_CHECK", "0") == "1"
# How the bypassed Engram shards are exposed in the output directory.
LINK_MODE = "symlink"

# Tensors that must not be touched by the conversion. The two Engram shards
# (~95 GiB each) hold only `engram.*` tensors: the lookup tables plus the small
# `engram.wkv` projection and its E8M0 block scale. The whole shard is kept
# byte-identical and merged back after the conversion, which leaves
# `engram.wkv` in its official FP8 + `.scale` form (same as the msmodelslim
# reference); serving it requires the matching loader support in vLLM-Ascend.
BYPASS_TENSORS = (r"\.engram\.",)

# Quantization scope, identical to the msmodelslim recipe. Anchored regexes
# cover both the backbone (`layers.N`) and the three DSpark/MTP stages
# (`mtp.N`); everything else stays in its original dtype.
ROUTED_EXPERT_TARGETS = (
    r"re:^(?:layers\.\d+|mtp\.\d+)\.ffn\.experts\.\d+\.(?:w1|w2|w3)$",
)
DENSE_TARGETS = (
    r"re:^(?:layers\.\d+|mtp\.\d+)\.(?:"
    r"attn\.(?:wkv|wq_a|wq_b|wo_a|wo_b|indexer\.wq_b)"
    r"|ffn\.shared_experts\.(?:w1|w2|w3)"
    r"|main_proj)$",
)
IGNORE = (
    r"re:.*engram.*",
    r"re:.*vision.*",
    r"re:.*aligner.*",
    r"re:.*ffn\.gate$",
    r"re:.*indexer\.wk$",
    r"re:.*compressor\..*",
    r"re:.*hc_.*",
    r"re:.*embed$",
    r"re:.*head$",
)
# Modules re-quantized on every device by the parity check.
PARITY_SAMPLES = (
    "layers.10.ffn.experts.0.w1",  # packed MXFP4 expert
    "layers.10.ffn.experts.0.w2",
    "mtp.0.ffn.experts.5.w3",  # DSpark-stage expert
    "layers.10.attn.wq_b",  # MXFP8 block-scaled attention projection
    "layers.10.ffn.shared_experts.w1",  # MXFP8 shared expert
    "mtp.0.main_proj",  # DSpark main projection
)


def _scheme(preset: str, targets: tuple[str, ...], fmt: str) -> QuantizationScheme:
    # The per-group format is what vLLM-Ascend uses to detect
    # W4A4_MXFP4 / W8A8_MXFP8; the global format becomes "mixed-precision".
    scheme = preset_name_to_scheme(preset, targets=list(targets))
    scheme.format = fmt
    return scheme


def build_config() -> QuantizationConfig:
    return QuantizationConfig(
        config_groups={
            "routed_experts": _scheme(
                "MXFP4", ROUTED_EXPERT_TARGETS, "mxfp4-pack-quantized"
            ),
            "dense": _scheme("MXFP8", DENSE_TARGETS, "mxfp8-quantized"),
        },
        ignore=list(IGNORE),
        quantization_status=QuantizationStatus.INITIALIZED,
    )


def _devices() -> list[str]:
    devices = [d.strip() for d in DEVICE.split(",") if d.strip()]
    if not devices:
        raise ValueError(f"DEVICE must name at least one torch device, got {DEVICE!r}")
    if any(d.startswith("npu") for d in devices):
        try:
            import torch_npu  # noqa: F401 -- registers the npu backend
        except ImportError as error:
            raise RuntimeError(
                "NPU conversion needs torch_npu; run inside an Ascend container"
            ) from error
    return devices


def _scheme_for(
    module_name: str, config: QuantizationConfig
) -> QuantizationScheme | None:
    from compressed_tensors.utils import match_name

    for scheme in config.config_groups.values():
        if any(match_name(module_name, target) for target in scheme.targets):
            return scheme
    return None


def _normalize_negative_zero(packed: torch.Tensor) -> torch.Tensor:
    """compressed_tensors writes -0 (code 8) as +0; align both sides."""
    low = packed & 0x0F
    high = packed >> 4
    low = torch.where(low == 8, torch.zeros_like(low), low)
    high = torch.where(high == 8, torch.zeros_like(high), high)
    return (high << 4) | low


def _requantize_on(
    model_path: str, module_name: str, scheme: QuantizationScheme, device: str
) -> dict[str, torch.Tensor]:
    """Decode one official module and re-quantize it on ``device``."""
    with open(os.path.join(model_path, "model.safetensors.index.json")) as file:
        weight_map = json.load(file)["weight_map"]
    tensors = {}
    for suffix in ("weight", "scale"):
        name = f"{module_name}.{suffix}"
        with safe_open(os.path.join(model_path, weight_map[name]), framework="pt") as f:
            tensor = f.get_tensor(name)
        if tensor.dtype == torch.float8_e8m0fnu:
            # Move the raw E8M0 bytes; the dequantizer accepts uint8 scales.
            tensor = tensor.view(torch.uint8)
        tensors[name] = tensor.to(device)
    decoded = MXFPDequantizer(dtype=torch.bfloat16).process(tensors)[
        f"{module_name}.weight"
    ]
    quantized = initialize_quantized_linear(decoded, scheme, torch.device(device))
    calibrate_weight(quantized)
    compress_module(quantized)
    return {name: tensor.cpu() for name, tensor in quantized.state_dict().items()}


def _as_bytes(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.view(torch.uint8) if tensor.dtype in _FLOAT8_DTYPES else tensor


def _same_bytes(left: torch.Tensor, right: torch.Tensor, *, packed: bool) -> bool:
    if left.dtype != right.dtype or left.shape != right.shape:
        return False
    if packed:
        return torch.equal(
            _normalize_negative_zero(left), _normalize_negative_zero(right)
        )
    return torch.equal(_as_bytes(left), _as_bytes(right))


def check_device_parity(model_path: str, devices: list[str]) -> None:
    """Re-quantize sample modules on CPU and on each device; fail on any difference.

    RTN with the MX scheme is deterministic, so a device that reproduces the
    CPU bytes for the sampled expert (FP4) and dense (FP8) modules can be
    trusted for the full conversion.
    """
    config = build_config()
    for module_name in PARITY_SAMPLES:
        scheme = _scheme_for(module_name, config)
        if scheme is None:
            raise ValueError(
                f"{module_name} matches no config group; update PARITY_SAMPLES"
            )
        reference = _requantize_on(model_path, module_name, scheme, "cpu")
        for device in devices:
            if device == "cpu":
                continue
            try:
                candidate = _requantize_on(model_path, module_name, scheme, device)
            except Exception as error:
                raise RuntimeError(
                    f"Device parity could not run for {module_name} on {device}: "
                    f"{type(error).__name__}: {error}. The NPU stack does not support "
                    "an operator this conversion needs; use DEVICE='cpu'."
                ) from error
            for name, expected in reference.items():
                got = candidate[name]
                if not _same_bytes(expected, got, packed=name.endswith("_packed")):
                    raise RuntimeError(
                        f"Device parity failed for {name} on {device}: "
                        f"the NPU result differs from the CPU reference. "
                        "Do not convert the full checkpoint on this device."
                    )
        print(f"parity OK: {module_name} ({len(devices)} device(s))")


def audit(save_dir: str) -> dict[str, object]:
    with open(os.path.join(save_dir, "model.safetensors.index.json")) as file:
        weight_map = json.load(file)["weight_map"]
    counts = {"weight_packed": 0, "weight_scale": 0, "weight": 0, "scale": 0}
    for name in weight_map:
        for suffix in counts:
            if name.endswith("." + suffix):
                counts[suffix] += 1
                break
    with open(os.path.join(save_dir, "config.json")) as file:
        quantization_config = json.load(file)["quantization_config"]
    formats = {
        group.get("format") for group in quantization_config["config_groups"].values()
    }
    counts["global_format"] = quantization_config["format"]
    counts["group_formats"] = ",".join(sorted(f for f in formats if f))
    return counts


def main():
    devices = _devices()
    os.makedirs(SAVE_DIR, exist_ok=True)
    if os.path.exists(os.path.join(SAVE_DIR, "model.safetensors.index.json")):
        raise FileExistsError(f"{SAVE_DIR} already holds a converted checkpoint")

    if not SKIP_PARITY_CHECK and any(d != "cpu" for d in devices):
        check_device_parity(MODEL_PATH, devices)

    plan = find_bypass_shards(MODEL_PATH, [re.compile(p) for p in BYPASS_TENSORS])
    view = build_conversion_view(plan, VIEW_DIR, link_mode="symlink")
    print(
        f"Conversion view: {view} "
        f"(bypassing {len(plan.bypassed_shards)} Engram shard(s))"
    )

    # Decode every module that owns an E8M0 `.scale` in the view (experts and
    # dense weights); the Engram shards are not part of the view, so their FP8
    # tables and `engram.wkv` stay as-is.
    dequantizer = MXFPDequantizer.from_pretrained(
        view,
        ignore=[r"re:.*engram.*", r"re:.*vision.*", r"re:.*aligner.*"],
    )

    model_free_ptq(
        model_stub=view,
        save_directory=SAVE_DIR,
        # ``ignore`` already lives on the config; passing it again would
        # duplicate every entry in the exported quantization_config.
        config=build_config(),
        max_workers=MAX_WORKERS,
        device=devices,
        converter=dequantizer,
    )

    merged = merge_bypassed_shards(plan, SAVE_DIR, link_mode=LINK_MODE)
    merged_gib = merged["bytes"] / 2**30
    print(
        f"Merged back {merged['shards']} shard(s), {merged['tensors']} tensors,"
        f" {merged_gib:.2f} GiB"
    )
    print("Audit:", json.dumps(audit(SAVE_DIR), indent=2))


if __name__ == "__main__":
    main()
