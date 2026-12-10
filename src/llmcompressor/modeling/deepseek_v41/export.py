# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# This file is a part of the vllm-ascend project.
"""Write a compressed-tensors checkpoint from the transformed reference model.

The quantization scope mirrors the msModelSlim ``DeepSeek-V4.1-Flash-1017-w4a8``
recipe and the tensor names stay in the checkpoint namespace:

* routed experts ``layers.N.ffn.experts.M.{w1,w2,w3}``: INT4 per-channel weights
  (SSZ) with dynamic INT8 per-token activations;
* ``attn.wq_b``, ``attn.indexer.wq_b`` and ``ffn.shared_experts.{w1,w2,w3}``:
  INT8 per-channel weights (MinMax) with dynamic INT8 per-token activations;
* everything else stays in floating point.

Weights are quantized one module at a time with the same helpers as the
model-free path, so the on-disk layout is identical to a ``model_free_ptq``
export.
"""

import json
import re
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
INT4_TARGET = r"^layers\.\d+\.ffn\.experts\.\d+\.(?:w1|w2|w3)$"
INT8_TARGET = (
    r"^layers\.\d+\.(?:"
    r"attn\.wq_b"
    r"|attn\.indexer\.wq_b"
    r"|ffn\.shared_experts\.(?:w1|w2|w3)"
    r")$"
)
DEFAULT_SHARD_BYTES = 4 * 1024**3
# Parameters the reference keeps outside BF16: mixing coefficients in FP32 and
# per-expert router biases in FP32. Names are relative to a block.
KEEP_DTYPE = re.compile(r"(?:^|\.)hc_|\.ffn\.gate\.bias")


@dataclass
class QuantScope:
    """Which modules are quantized and how."""

    expert_format: str = "int-quantized"
    expert_observer: str = "ssz"
    expert_step: int = 50
    schemes: dict[str, QuantizationScheme] = field(init=False)

    def __post_init__(self) -> None:
        self.schemes = {
            INT4_TARGET: QuantizationScheme(
                targets=[f"re:{INT4_TARGET}"],
                weights=QuantizationArgs(
                    num_bits=4,
                    type="int",
                    strategy="channel",
                    symmetric=True,
                    dynamic=False,
                    observer=self.expert_observer,
                    observer_kwargs={"step": self.expert_step}
                    if self.expert_observer == "ssz"
                    else None,
                ),
                input_activations=QuantizationArgs(**DYNAMIC_INT8),
                format=self.expert_format,
            ),
            INT8_TARGET: QuantizationScheme(
                targets=[f"re:{INT8_TARGET}"],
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
        for target, scheme in self.schemes.items():
            if any(match_name(module_name, candidate) for candidate in scheme.targets):
                return scheme
        return None

    def quantization_config(self) -> dict:
        formats = {scheme.format for scheme in self.schemes.values()}
        config = QuantizationConfig(
            config_groups={
                "routed_experts": self.schemes[INT4_TARGET],
                "w8a8": self.schemes[INT8_TARGET],
            },
            ignore=[],
            quantization_status=QuantizationStatus.COMPRESSED,
            format=next(iter(formats)) if len(formats) == 1 else "mixed-precision",
        )
        dumped = config.model_dump()
        dumped["quant_method"] = "compressed-tensors"
        return dumped


def quantized_state(
    module_name: str, weight: torch.Tensor, scheme: QuantizationScheme
) -> dict[str, torch.Tensor]:
    """Quantize one 2-D weight and return its compressed state dict."""
    module = initialize_quantized_linear(weight.detach(), scheme, weight.device)
    calibrate_weight(module)
    compress_module(module)
    return {
        f"{module_name}.{name}": tensor for name, tensor in module.state_dict().items()
    }


class CheckpointWriter:
    """Accumulate tensors and write ``model-XXXXX-of-XXXXX.safetensors`` shards.

    The shard total is only known at the end, so files are first written as
    ``model-NNNNN-of-XXXXX.safetensors`` and renamed by :meth:`finish`.
    """

    _PLACEHOLDER = "XXXXX"

    def __init__(self, save_dir: str | Path, shard_bytes: int = DEFAULT_SHARD_BYTES):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        if (self.save_dir / "model.safetensors.index.json").exists():
            raise FileExistsError(f"{self.save_dir} already holds a checkpoint")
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
            name: renamed[shard] for name, shard in self.weight_map.items()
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
