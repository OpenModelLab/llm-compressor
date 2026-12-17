# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# This file is a part of the vllm-ascend project.
"""Write a compressed-tensors checkpoint from the transformed reference model.

The quantization scope mirrors the msModelSlim ``DeepSeek-V4.1-Flash-1017-w4a8``
recipe and the tensor names stay in the checkpoint namespace:

* routed experts ``layers.N.ffn.experts.M.{w1,w2,w3}``: INT4 per-channel weights
  (SSZ) with dynamic INT8 per-token activations, stored ``pack-quantized``
  (``weight_packed`` int32, ``weight_scale``, ``weight_shape``);
* ``attn.wq_b``, ``attn.indexer.wq_b`` and ``ffn.shared_experts.{w1,w2,w3}``:
  INT8 per-channel weights (MinMax) with dynamic INT8 per-token activations,
  stored ``int-quantized``;
* everything else stays in floating point.

Weights are quantized one module at a time with the same helpers as the
model-free path, so the on-disk codes are those of a ``model_free_ptq``
export. The INT4 codes are packed densely with compressed-tensors, eight per
int32, which halves the expert storage against one code per byte.
"""

import json
import os
import re
import shutil
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import torch
from compressed_tensors.compressors import compress_module
from compressed_tensors.quantization import (
    QuantizationArgs,
    QuantizationConfig,
    QuantizationScheme,
    QuantizationStatus,
)
from compressed_tensors.utils import match_name
from safetensors.torch import save_file

from llmcompressor.entrypoints.model_free.lifecycle import (
    calibrate_weight,
    initialize_quantized_linear,
)

DYNAMIC_INT8 = dict(
    num_bits=8, type="int", strategy="token", symmetric=True, dynamic=True
)
EXPERT_TARGET = r"^layers\.{}\.ffn\.experts\.\d+\.(?:w1|w2|w3)$"
INT8_TARGET = (
    r"^layers\.\d+\.(?:"
    r"attn\.wq_b"
    r"|attn\.indexer\.wq_b"
    r"|ffn\.shared_experts\.(?:w1|w2|w3)"
    r")$"
)
DEFAULT_SHARD_BYTES = 4 * 1024**3
ROTATION_FILE = "optional/quarot.safetensors"
_HEADER_LENGTH_BYTES = 8
_COPY_BUFFER_BYTES = 8 * 1024**2
# Parameters the reference keeps outside BF16: mixing coefficients in FP32 and
# per-expert router biases in FP32. Names are relative to a block.
KEEP_DTYPE = re.compile(r"(?:^|\.)(?:hc_|ffn\.gate\.bias)")


@dataclass
class QuantScope:
    """Which modules are quantized and how."""

    expert_step: int = 50
    expert_int8_layers: tuple[int, ...] = ()
    schemes: dict[str, QuantizationScheme] = field(init=False)

    def __post_init__(self) -> None:
        w4_layers = r"\d+"
        w8_targets = [f"re:{INT8_TARGET}"]
        if self.expert_int8_layers:
            selected = "|".join(map(str, self.expert_int8_layers))
            w4_layers = rf"(?!(?:{selected})\.)\d+"
            w8_targets.append("re:" + EXPERT_TARGET.format(f"(?:{selected})"))
        self.schemes = {
            "routed_experts": QuantizationScheme(
                targets=["re:" + EXPERT_TARGET.format(w4_layers)],
                weights=QuantizationArgs(
                    num_bits=4,
                    type="int",
                    strategy="channel",
                    symmetric=True,
                    dynamic=False,
                    observer="ssz",
                    observer_kwargs={"step": self.expert_step},
                ),
                input_activations=QuantizationArgs(**DYNAMIC_INT8),
                format="pack-quantized",
            ),
            "w8a8": QuantizationScheme(
                targets=w8_targets,
                weights=QuantizationArgs(
                    num_bits=8,
                    type="int",
                    strategy="channel",
                    symmetric=True,
                    dynamic=False,
                    observer="minmax",
                ),
                input_activations=QuantizationArgs(**DYNAMIC_INT8),
                format="int-quantized",
            ),
        }

    def scheme_for(self, module_name: str) -> QuantizationScheme | None:
        for scheme in self.schemes.values():
            if any(match_name(module_name, candidate) for candidate in scheme.targets):
                return scheme
        return None

    def quantization_config(self) -> dict:
        config = QuantizationConfig(
            config_groups=self.schemes,
            ignore=[],
            quantization_status=QuantizationStatus.COMPRESSED,
            # The groups store their weights differently (packed INT4, INT8).
            format="mixed-precision",
        )
        dumped = config.model_dump()
        dumped["quant_method"] = "compressed-tensors"
        dumped["optional"] = {
            "quarot": {"rotation_map": {"global_rotation": ROTATION_FILE}}
        }
        return dumped


def quantized_state(
    module_name: str, weight: torch.Tensor, scheme: QuantizationScheme
) -> dict[str, torch.Tensor]:
    """Quantize one 2-D weight and return its compressed state dict.

    The scale is searched where ``weight`` lives. Sub-byte codes are then
    packed on the host: packing is integer-only, so its result does not
    depend on the device, and the packing operators stay off the NPU.
    """
    module = initialize_quantized_linear(weight.detach(), scheme, weight.device)
    calibrate_weight(module)
    if scheme.weights.num_bits < 8:
        module.to("cpu")
    compress_module(module)
    return {
        f"{module_name}.{name}": tensor for name, tensor in module.state_dict().items()
    }


def _copy_tensor_shard(source: Path, destination: Path, names: list[str]) -> int:
    """Copy safetensors tensor bytes without loading them into torch."""
    with source.open("rb") as incoming:
        header_length = int.from_bytes(incoming.read(_HEADER_LENGTH_BYTES), "little")
        data_start = _HEADER_LENGTH_BYTES + header_length
        data_size = os.fstat(incoming.fileno()).st_size - data_start
        if data_size < 0:
            raise ValueError(f"Invalid safetensors header length in {source}")
        original = json.loads(incoming.read(header_length))
        metadata = original.pop("__metadata__", None)

        entries = {}
        data_ranges = []
        copied_bytes = 0
        for name in names:
            spec = original[name]
            start, end = spec["data_offsets"]
            if not 0 <= start <= end <= data_size:
                raise ValueError(f"Invalid safetensors offsets for {name} in {source}")
            entries[name] = {
                **spec,
                "data_offsets": [copied_bytes, copied_bytes + end - start],
            }
            copied_bytes += end - start
            data_ranges.append((start, end))

        if entries.keys() == original.keys():
            shutil.copyfile(source, destination)
            return copied_bytes

        if metadata is not None:
            entries["__metadata__"] = metadata
        header = json.dumps(entries, separators=(",", ":")).encode("utf-8")
        header += b" " * (-len(header) % _HEADER_LENGTH_BYTES)
        with destination.open("xb") as outgoing:
            outgoing.write(len(header).to_bytes(_HEADER_LENGTH_BYTES, "little"))
            outgoing.write(header)
            for start, end in data_ranges:
                incoming.seek(data_start + start)
                remaining = end - start
                while remaining:
                    chunk = incoming.read(min(_COPY_BUFFER_BYTES, remaining))
                    if not chunk:
                        raise EOFError(f"Truncated safetensors payload in {source}")
                    outgoing.write(chunk)
                    remaining -= len(chunk)
    return copied_bytes


class CheckpointWriter:
    """Accumulate tensors and write ``model-XXXXX-of-XXXXX.safetensors`` shards.

    The shard total is only known at the end, so files are first written as
    ``model-NNNNN-of-XXXXX.safetensors`` and renamed by :meth:`finish`.
    """

    _PLACEHOLDER = "XXXXX"

    def __init__(self, save_dir: str | Path, shard_bytes: int = DEFAULT_SHARD_BYTES):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        if any(self.save_dir.iterdir()):
            raise FileExistsError(f"{self.save_dir} must be empty")
        self.shard_bytes = shard_bytes
        self.weight_map: dict[str, str] = {}
        self.total_bytes = 0
        self._shards = 0
        self._pending: dict[str, torch.Tensor] = {}
        self._pending_bytes = 0

    def add(self, name: str, tensor: torch.Tensor) -> None:
        tensor = tensor.detach().to("cpu").contiguous()
        # A tensor stored under two names (the draft's copy of the embedding)
        # must not share storage with its alias inside one shard.
        if any(
            tensor.data_ptr() == pending.data_ptr()
            for pending in self._pending.values()
        ):
            tensor = tensor.clone()
        self._pending[name] = tensor
        self._pending_bytes += tensor.numel() * tensor.element_size()
        if self._pending_bytes >= self.shard_bytes:
            self.flush()

    def add_module(
        self,
        scope: QuantScope,
        module_name: str,
        weight: torch.Tensor,
        dtype: torch.dtype,
    ) -> None:
        """Quantize ``weight`` when it is in scope, otherwise store it as float."""
        scheme = scope.scheme_for(module_name)
        if scheme is not None:
            for name, tensor in quantized_state(module_name, weight, scheme).items():
                self.add(name, tensor)
        else:
            self.add(f"{module_name}.weight", weight.detach().to(dtype))

    def flush(self) -> None:
        if not self._pending:
            return
        self._shards += 1
        path = self.save_dir / self._shard_name(self._shards, self._PLACEHOLDER)
        save_file(self._pending, str(path), metadata={"format": "pt"})
        for tensor_name, tensor in self._pending.items():
            self.weight_map[tensor_name] = path.name
            self.total_bytes += tensor.numel() * tensor.element_size()
        self._pending, self._pending_bytes = {}, 0

    def copy_engram_tables(
        self, checkpoint: Path, weight_map: dict[str, str], layer_ids: tuple[int, ...]
    ) -> None:
        """Emit only the table data and scales, even from mixed source shards."""
        names_by_shard: dict[str, list[str]] = defaultdict(list)
        for layer in layer_ids:
            for suffix in ("weight", "scale"):
                name = f"layers.{layer}.engram.embed.{suffix}"
                names_by_shard[weight_map[name]].append(name)
        for index, (shard, names) in enumerate(names_by_shard.items(), start=1):
            filename = f"model-engram-{index:05d}.safetensors"
            self.total_bytes += _copy_tensor_shard(
                checkpoint / shard, self.save_dir / filename, names
            )
            self.weight_map.update(dict.fromkeys(names, filename))

    @classmethod
    def _shard_name(cls, index, total) -> str:
        return f"model-{index:05d}-of-{total}.safetensors"

    def finish(self, model_config: dict) -> dict[str, str]:
        """Write ``config.json`` and the index; rename shards to their final total."""
        self.flush()
        renamed = {}
        for index in range(1, self._shards + 1):
            old = self._shard_name(index, self._PLACEHOLDER)
            new = self._shard_name(index, self._shards)
            (self.save_dir / old).rename(self.save_dir / new)
            renamed[old] = new
        self.weight_map = {
            name: renamed.get(shard, shard) for name, shard in self.weight_map.items()
        }
        (self.save_dir / "config.json").write_text(
            json.dumps(model_config, indent=2) + "\n"
        )
        index = {
            "metadata": {"total_size": self.total_bytes},
            "weight_map": self.weight_map,
        }
        (self.save_dir / "model.safetensors.index.json").write_text(
            json.dumps(index, indent=2) + "\n"
        )
        return self.weight_map
