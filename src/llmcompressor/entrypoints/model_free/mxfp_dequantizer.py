"""
Dequantize checkpoints stored in the OCP microscaling (MX) layout used by the
official DeepSeek-V4.1-Flash release.

The checkpoint declares ``quant_method: fp8`` with ``scale_fmt: ue8m0`` and
``expert_dtype: fp4``. Each quantized ``<module>.weight`` is paired with a
``<module>.scale`` tensor holding biased E8M0 exponents (one power of two per
scale element):

- routed experts: packed FP4 (E2M1, two values per byte, low nibble first) with
  one scale per 32 values along the input dimension, shapes ``[N, K/2]`` and
  ``[N, K/32]``
- dense weights: FP8 (E4M3) with one scale per 32x32 block, shapes ``[N, K]``
  and ``[ceil(N/32), ceil(K/32)]``
- row-grouped tables (e.g. Engram lookups): FP8 (E4M3) with one scale per 32
  values along the input dimension, scales ``[N, K/32]``

Decoding is exact for FP4 (every code is a small multiple of a power of two),
so re-quantizing the decoded weights with a matching MXFP4 scheme reproduces
the original codes and scales. This converter follows the same protocol as
``compressed_tensors.entrypoints.convert.FP8BlockDequantizer`` and is meant to
be chained before ``ModelFreePtqConverter``.
"""

import os
from collections.abc import Iterable, Mapping

import torch
from compressed_tensors.entrypoints.convert import Converter
from compressed_tensors.quantization import QuantizationConfig
from compressed_tensors.utils import match_name
from compressed_tensors.utils.safetensors_load import (
    get_checkpoint_files,
    get_weight_map,
    str_to_torch_dtype,
)

__all__ = [
    "MXFPDequantizer",
    "dequantize_mxfp4_weight",
    "dequantize_mxfp8_block_weight",
    "dequantize_mxfp8_group_weight",
    "e8m0_to_power_of_two",
    "register_e8m0_dtype",
]

# E2M1 element format: 1 sign bit, 2 exponent bits, 1 mantissa bit.
# Index 8 is negative zero and decodes to the same value as index 0.
FP4_E2M1_VALUES = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)
E8M0_BIAS = 127
E8M0_SAFETENSORS_DTYPE = "F8_E8M0"
MX_GROUP_SIZE = 32
MX_BLOCK_SIZE = (32, 32)
_PACKED_FP4_DTYPES = ("torch.float4_e2m1fn_x2",)
_BYTE_STORAGE_DTYPES = (torch.int8, torch.uint8)


def register_e8m0_dtype() -> None:
    """
    Teach compressed_tensors' meta-tensor loader about the ``F8_E8M0`` dtype.

    Checkpoints quantized with E8M0 microscaling store their scales as
    ``torch.float8_e8m0fnu``. ``convert_checkpoint`` first validates every shard
    on meta tensors, mapping the safetensors dtype name through
    ``compressed_tensors.utils.safetensors_load.str_to_torch_dtype``, which
    does not know ``F8_E8M0`` and raises ``KeyError`` before any converter
    runs. Registering the mapping is side-effect free when the entry already
    exists (e.g. once compressed-tensors ships it) and is a no-op on torch
    builds without the dtype.
    """
    e8m0 = getattr(torch, "float8_e8m0fnu", None)
    if e8m0 is not None:
        str_to_torch_dtype.setdefault(E8M0_SAFETENSORS_DTYPE, e8m0)


register_e8m0_dtype()


def e8m0_to_power_of_two(scale: torch.Tensor) -> torch.Tensor:
    """
    Interpret an E8M0 scale tensor as float powers of two.

    Accepts ``torch.float8_e8m0fnu`` (viewed as its raw byte) or an integer
    tensor holding the biased exponent (``uint8``/``int8``). The conversion is
    meta-safe: it only uses ``view``, integer casts and ``exp2``.

    :param scale: E8M0 scale tensor, any shape
    :return: float32 tensor of the same shape holding ``2 ** (raw - 127)``
    """
    if scale.dtype == torch.float8_e8m0fnu:
        raw = scale.view(torch.uint8)
    elif scale.dtype == torch.uint8:
        raw = scale
    else:
        raise TypeError(
            "Expected an E8M0 scale tensor stored as torch.float8_e8m0fnu or "
            f"torch.uint8 (biased exponent), got dtype {scale.dtype}"
        )
    exponent = raw.to(torch.int16) - E8M0_BIAS
    return torch.exp2(exponent.to(torch.float32))


def _low_nibble_first_values(packed: torch.Tensor) -> torch.Tensor:
    """
    Unpack packed FP4 bytes into ``[N, K]`` float values, low nibble first.

    The lookup table is materialized on the tensor's own device so the decode
    also runs on meta tensors during converter validation.
    """
    rows, packed_cols = packed.shape
    raw = packed.view(torch.uint8) if packed.dtype == torch.int8 else packed
    lut = torch.tensor(FP4_E2M1_VALUES, device=raw.device, dtype=torch.float32)
    low = lut[(raw & 0x0F).long()]
    high = lut[(raw >> 4).long()]
    return torch.stack((low, high), dim=-1).reshape(rows, packed_cols * 2)


def _apply_group_scales(
    values: torch.Tensor, scale: torch.Tensor, group_size: int
) -> torch.Tensor:
    rows, cols = values.shape
    if cols % group_size != 0:
        raise ValueError(
            f"Input dimension {cols} is not divisible by group size {group_size}"
        )
    scales = e8m0_to_power_of_two(scale)
    grouped = values.reshape(rows, cols // group_size, group_size)
    return (grouped * scales.unsqueeze(-1)).reshape(rows, cols)


def _scale_shape_error(
    kind: str, weight: torch.Tensor, scale: torch.Tensor, expected: tuple[int, ...]
) -> ValueError:
    return ValueError(
        f"{kind} scale shape {tuple(scale.shape)} does not match weight "
        f"{tuple(weight.shape)} (expected {expected})"
    )


def dequantize_mxfp4_weight(
    weight: torch.Tensor,
    scale: torch.Tensor,
    group_size: int = MX_GROUP_SIZE,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """
    Dequantize a packed MXFP4 weight to a floating point ``[N, K]`` tensor.

    :param weight: packed FP4 tensor of shape ``[N, K/2]`` (two values per byte,
      low nibble first), stored as ``uint8``/``int8``/``float4_e2m1fn_x2``
    :param scale: E8M0 scales of shape ``[N, K/group_size]``
    :param group_size: number of input values sharing one scale
    :param dtype: dtype of the returned dequantized weight
    :return: dequantized weight of shape ``[N, K]``
    """
    if weight.ndim != 2:
        raise ValueError(
            f"Expected a 2D packed FP4 weight, got shape {tuple(weight.shape)}"
        )
    rows, packed_cols = weight.shape
    cols = packed_cols * 2
    expected_scale = (rows, cols // group_size)
    if tuple(scale.shape) != expected_scale:
        raise _scale_shape_error("FP4", weight, scale, expected_scale)
    values = _low_nibble_first_values(weight)
    return _apply_group_scales(values, scale, group_size).to(dtype)


def dequantize_mxfp8_group_weight(
    weight: torch.Tensor,
    scale: torch.Tensor,
    group_size: int = MX_GROUP_SIZE,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """
    Dequantize an FP8 weight with one E8M0 scale per ``group_size`` input values.

    :param weight: FP8 (E4M3) tensor of shape ``[N, K]``
    :param scale: E8M0 scales of shape ``[N, K/group_size]``
    :param group_size: number of input values sharing one scale
    :param dtype: dtype of the returned dequantized weight
    :return: dequantized weight of shape ``[N, K]``
    """
    rows, cols = weight.shape
    expected_scale = (rows, cols // group_size)
    if tuple(scale.shape) != expected_scale:
        raise _scale_shape_error("Group", weight, scale, expected_scale)
    values = weight.to(torch.float32)
    return _apply_group_scales(values, scale, group_size).to(dtype)


def dequantize_mxfp8_block_weight(
    weight: torch.Tensor,
    scale: torch.Tensor,
    block_size: tuple[int, int] = MX_BLOCK_SIZE,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """
    Dequantize an FP8 weight with one E8M0 scale per ``block_size`` block.

    :param weight: FP8 (E4M3) tensor of shape ``[N, K]``
    :param scale: E8M0 scales of shape ``[ceil(N/bh), ceil(K/bw)]``
    :param block_size: ``(block_height, block_width)`` of the scale grid
    :param dtype: dtype of the returned dequantized weight
    :return: dequantized weight of shape ``[N, K]``
    """
    rows, cols = weight.shape
    block_height, block_width = block_size
    if rows % block_height != 0 or cols % block_width != 0:
        raise ValueError(
            f"Weight shape {tuple(weight.shape)} is not divisible "
            f"by block size {block_size}"
        )
    expected_scale = (rows // block_height, cols // block_width)
    if tuple(scale.shape) != expected_scale:
        raise _scale_shape_error("Block", weight, scale, expected_scale)
    values = weight.to(torch.float32)
    scales = e8m0_to_power_of_two(scale)
    blocked = values.reshape(
        rows // block_height, block_height, cols // block_width, block_width
    )
    dequantized = blocked * scales[:, None, :, None]
    return dequantized.reshape(rows, cols).to(dtype)


def _is_packed_fp4(weight: torch.Tensor, scale: torch.Tensor, group_size: int) -> bool:
    if str(weight.dtype) in _PACKED_FP4_DTYPES:
        return True
    if weight.dtype not in _BYTE_STORAGE_DTYPES:
        return False
    rows, packed_cols = weight.shape
    return tuple(scale.shape) == (rows, packed_cols * 2 // group_size)


class MXFPDequantizer(Converter):
    """
    Dequantize a checkpoint whose quantized weights use E8M0 microscaling.

    Targeted ``<module>.weight`` tensors are decoded to ``dtype`` and their
    ``<module>.scale`` companion is removed. Untargeted modules (norms,
    embeddings, Engram tables, ...) are left untouched.
    """

    def __init__(
        self,
        targets: Iterable[str] = tuple(),
        ignore: Iterable[str] = tuple(),
        dtype: torch.dtype = torch.bfloat16,
        scale_name: str = "scale",
        group_size: int = MX_GROUP_SIZE,
        block_size: tuple[int, int] = MX_BLOCK_SIZE,
    ):
        """
        :param targets: module names or regexes to dequantize; empty targets all
          quantizable modules
        :param ignore: module names or regexes to leave untouched
        :param dtype: dtype of the dequantized weights
        :param scale_name: scale tensor suffix in the checkpoint
        :param group_size: number of input values sharing one E8M0 scale
        :param block_size: block shape of FP8 block scales
        """
        self.targets = list(targets)
        self.ignore = list(ignore)
        self.dtype = dtype
        self.scale_name = scale_name
        self.group_size = group_size
        self.block_size = tuple(block_size)
        self._checkpoint_targets: frozenset[str] | None = None

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str | os.PathLike,
        targets: Iterable[str] = tuple(),
        ignore: Iterable[str] = tuple(),
        dtype: torch.dtype = torch.bfloat16,
        scale_name: str = "scale",
        group_size: int = MX_GROUP_SIZE,
        block_size: tuple[int, int] = MX_BLOCK_SIZE,
    ) -> "MXFPDequantizer":
        """
        Build the converter by scanning the checkpoint for scale tensors.

        Every module that owns a ``<module>.<scale_name>`` tensor is
        dequantized (except ignored ones); ``targets`` only narrows the search
        when the checkpoint has no scale tensors to scan.

        :param model_name_or_path: HuggingFace stub or local checkpoint path
        :param targets: module names or regexes to dequantize when the scan is
          inconclusive
        :param ignore: module names or regexes to leave untouched
        :param dtype: dtype of the dequantized weights
        :param scale_name: scale tensor suffix in the checkpoint
        :param group_size: number of input values sharing one E8M0 scale
        :param block_size: block shape of FP8 block scales
        """
        model_files = get_checkpoint_files(model_name_or_path)
        weight_map = get_weight_map(model_files)
        checkpoint_targets = frozenset(
            name.rpartition(".")[0]
            for name in weight_map
            if name.rpartition(".")[-1] == scale_name
        )
        if not checkpoint_targets:
            raise ValueError(
                f"No {scale_name} tensors found in checkpoint {model_name_or_path}"
            )
        converter = cls(
            targets=targets,
            ignore=ignore,
            dtype=dtype,
            scale_name=scale_name,
            group_size=group_size,
            block_size=block_size,
        )
        converter._checkpoint_targets = checkpoint_targets
        return converter

    def process(self, tensors: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """
        Dequantize targeted weights to ``dtype`` and drop their scale tensors.
        """
        tensors = dict(tensors)
        for name in list(tensors):
            module_name, _, param_name = name.rpartition(".")
            if (
                param_name != "weight"
                or module_name.endswith("norm")
                or not self._is_targeted(module_name)
            ):
                continue
            scale_name = f"{module_name}.{self.scale_name}"
            if scale_name not in tensors:
                raise KeyError(scale_name)
            tensors[name] = self._dequantize(tensors[name], tensors[scale_name])
            del tensors[scale_name]
        return tensors

    def validate(self, tensors: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """
        Run :meth:`process` on (possibly meta) tensors and fail fast on targeted
        weights that lack a scale or on scale tensors left behind.
        """
        try:
            tensors = self.process(tensors)
        except KeyError as e:
            raise ValueError(f"Missing expected scale tensor {e}") from e
        residual = [
            name
            for name in tensors
            if name.rpartition(".")[-1] == self.scale_name
            and self._is_targeted(name.rpartition(".")[0])
        ]
        if residual:
            raise ValueError(
                f"Found {len(residual)} scale tensors "
                f"that were not consumed: {residual}"
            )
        return tensors

    def update_config(
        self, config: QuantizationConfig | None
    ) -> QuantizationConfig | None:
        return None  # dequantizing removes quantization

    def get_dependencies(self, weight_name: str) -> set[str]:
        module_name, _, param_name = weight_name.rpartition(".")
        if param_name == "weight" and self._is_targeted(module_name):
            return {f"{module_name}.{self.scale_name}"}
        return set()

    def _dequantize(self, weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        if _is_packed_fp4(weight, scale, self.group_size):
            return dequantize_mxfp4_weight(weight, scale, self.group_size, self.dtype)
        if weight.ndim != 2:
            raise ValueError(f"Expected a 2D weight, got shape {tuple(weight.shape)}")
        if weight.dtype in _BYTE_STORAGE_DTYPES:
            # FP8 payloads are occasionally stored as raw bytes.
            weight = weight.view(torch.float8_e4m3fn)
        rows, cols = weight.shape
        if tuple(scale.shape) == (rows, cols // self.group_size):
            return dequantize_mxfp8_group_weight(
                weight, scale, self.group_size, self.dtype
            )
        return dequantize_mxfp8_block_weight(weight, scale, self.block_size, self.dtype)

    def _is_targeted(self, module_name: str) -> bool:
        if any(match_name(module_name, ignore) for ignore in self.ignore):
            return False
        if self._checkpoint_targets is not None:
            # The checkpoint scan is authoritative: every module owning a scale
            # tensor is dequantized, matching FP8BlockDequantizer.
            return module_name in self._checkpoint_targets
        return (
            len(self.targets) == 0
            or "Linear" in self.targets
            or any(match_name(module_name, target) for target in self.targets)
        )
