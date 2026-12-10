# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# This file is a part of the vllm-ascend project.
"""Load the DeepSeek-V4.1-Flash reference implementation for calibration.

Hugging Face ``transformers`` has no ``deepseek_v41`` model, so the calibration
graph is the reference implementation that ships with the official checkpoint
(``<checkpoint>/inference/model.py``). Its module tree uses the checkpoint
names (``layers.N.attn.wq_a``, ``layers.N.ffn.experts.M.w1``, ...), which keeps
transforms, quantization targets and the exported tensor names in one namespace.

The model is built on the ``meta`` device with BF16 linear weights and hydrated
one decoder layer at a time: a full BF16 copy of the routed experts would be
about 1.1 TB. The Engram lookup tables (about 203 GB) are never materialized;
rows are read on demand through a byte-level view of the official safetensors
file.
"""

import importlib.util
import json
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from llmcompressor.entrypoints.model_free import MXFPDequantizer
from llmcompressor.modeling.deepseek_v41 import reference_ops

# Bare module names the reference ``model.py`` imports from its own directory.
_REFERENCE_MODULES = ("engram", "vision")
_SAFETENSORS_HEADER_BYTES = 8
_SAFETENSORS_DTYPE_BYTES = {"F8_E4M3": 1, "F8_E8M0": 1, "BF16": 2, "F32": 4, "I32": 4}


class CalibrationLinear(torch.nn.Linear):
    """``torch.nn.Linear`` with the constructor signature of the reference ``Linear``.

    compressed-tensors only initializes ``torch.nn.Linear`` instances for
    quantization, so the reference linear classes are replaced by this one
    before the model is built. ``forward`` is the plain ``F.linear`` path the
    reference takes for BF16 weights.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        dtype: torch.dtype | None = None,
    ):
        super().__init__(
            in_features,
            out_features,
            bias=bias,
            dtype=dtype or torch.get_default_dtype(),
        )


class _MmapTensor:
    """Byte-level view of one safetensors tensor, indexed along its first axis."""

    def __init__(self, checkpoint_dir: Path, weight_map: dict[str, str], name: str):
        path = checkpoint_dir / weight_map[name]
        with open(path, "rb") as file:
            header_length = int.from_bytes(
                file.read(_SAFETENSORS_HEADER_BYTES), "little"
            )
            header = json.loads(file.read(header_length).decode("utf-8"))
        spec = header[name]
        self.shape = tuple(spec["shape"])
        row_bytes = (
            int(np.prod(self.shape[1:])) * _SAFETENSORS_DTYPE_BYTES[spec["dtype"]]
        )
        start = _SAFETENSORS_HEADER_BYTES + header_length + spec["data_offsets"][0]
        self._view = np.memmap(
            path,
            dtype=np.uint8,
            mode="r",
            offset=start,
            shape=(self.shape[0], row_bytes),
        )

    def __getitem__(self, row_ids) -> np.ndarray:
        return np.ascontiguousarray(self._view[row_ids])


class LazyEngramTable(torch.nn.Module):
    """Read and decode Engram table rows on demand from the official checkpoint.

    The table stays FP8 with one E8M0 scale per 32 values, exactly as stored.
    Rows touched by a lookup are decoded to BF16 and cached; the cache is
    cleared with :meth:`clear_cache` to bound host memory.
    """

    def __init__(self, checkpoint_dir: str | Path, tensor_name: str):
        super().__init__()
        weight_map = json.loads(
            (Path(checkpoint_dir) / "model.safetensors.index.json").read_text()
        )["weight_map"]
        self._codes = _MmapTensor(
            Path(checkpoint_dir), weight_map, f"{tensor_name}.weight"
        )
        self._scales = _MmapTensor(
            Path(checkpoint_dir), weight_map, f"{tensor_name}.scale"
        )
        self.width = self._codes.shape[-1]
        self.group = self.width // self._scales.shape[-1]
        if self.group * self._scales.shape[-1] != self.width:
            raise ValueError(
                f"{tensor_name}: scale shape {self._scales.shape} "
                f"does not tile width {self.width}"
            )
        self._cache: dict[int, torch.Tensor] = {}

    def clear_cache(self) -> None:
        self._cache.clear()

    def load_rows(self, row_ids: list[int]) -> torch.Tensor:
        """Decode ``[len(row_ids), width]`` rows for unique row indices."""
        codes = torch.from_numpy(self._codes[np.asarray(row_ids)]).reshape(
            len(row_ids), -1, self.group
        )
        # E8M0 stores a biased exponent: the value is 2^(byte - 127).
        scales = torch.from_numpy(self._scales[np.asarray(row_ids)]).reshape(
            len(row_ids), -1, 1
        )
        decoded = codes.float() * torch.exp2(scales.float() - 127)
        return decoded.reshape(len(row_ids), self.width).to(torch.bfloat16)

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        unique, inverse = torch.unique(indices.reshape(-1), return_inverse=True)
        rows = [int(row) for row in unique]
        missing = [row for row in rows if row not in self._cache]
        if missing:
            for row, value in zip(missing, self.load_rows(missing)):
                self._cache[row] = value
        gathered = torch.stack([self._cache[row] for row in rows])
        return gathered[inverse].reshape(*indices.shape, self.width)


class _KeyedSharedRuntime:
    """Per-sample replacement for the reference module's global ``shared_attn``.

    Layers hand the compressed KV, index keys and top-k indices to later layers
    through module-global state. Calibration visits blocks in layer-major order,
    so the state written for one sample would be overwritten before that
    sample's later layers run. Each sample therefore gets its own namespace,
    selected with ``key``.

    A source layer publishes its cache buffer *before* writing the current step
    into it, and later layers read through the published reference. The buffer
    must therefore stay live until the source block's forward returns;
    :meth:`seal` then replaces it with a private copy for that sample.

    ``device`` is where the resident block runs; the index builders of the
    reference implementation place their cached tables there.
    """

    _BUFFERS = ("compress_kv", "index_k")

    def __init__(self):
        self._states: dict[object, types.SimpleNamespace] = {}
        self.key = None
        self.device = "cpu"

    def reset(self) -> None:
        self._states.clear()

    def seal(self) -> None:
        """Snapshot the published cache buffers of the current sample."""
        state = self._state()
        for name in self._BUFFERS:
            value = getattr(state, name, None)
            if isinstance(value, torch.Tensor):
                setattr(state, name, value.clone())

    def _state(self) -> types.SimpleNamespace:
        return self._states.setdefault(self.key, types.SimpleNamespace())

    def __getattr__(self, name: str):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._state(), name)

    def __setattr__(self, name: str, value) -> None:
        if name.startswith("_") or name in ("key", "device"):
            object.__setattr__(self, name, value)
        else:
            setattr(self._state(), name, value)


@dataclass
class ReferenceModel:
    """The reference model prepared for streaming, layer-wise calibration."""

    module: types.ModuleType
    args: object
    model: torch.nn.Module
    checkpoint: Path
    weight_map: dict[str, str]
    shared: _KeyedSharedRuntime = field(default_factory=_KeyedSharedRuntime)


def _load_file_module(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def import_reference_module(inference_dir: str | Path) -> types.ModuleType:
    """Import the checkpoint's ``inference/model.py`` with torch fallback kernels.

    ``kernel.py`` in the checkpoint directory is TileLang and cannot run on NPU;
    :mod:`reference_ops` is registered under that name instead. The vision
    preprocessing module is replaced by a stub holding the token constants the
    reference imports; text-only calibration never calls it.
    """
    inference_dir = Path(inference_dir)
    stub = types.ModuleType("image_processor")
    for offset, name in enumerate(
        ("IMAGE", "IMAGE_END", "IMAGE_NEW_LINE", "IMAGE_START")
    ):
        setattr(stub, name, -1 - offset)

    names = ("kernel", "image_processor", *_REFERENCE_MODULES, "dsv41_reference_model")
    saved = {name: sys.modules.get(name) for name in names}
    sys.modules["kernel"] = reference_ops
    sys.modules["image_processor"] = stub
    try:
        for name in _REFERENCE_MODULES:
            _load_file_module(name, inference_dir / f"{name}.py")
        module = _load_file_module("dsv41_reference_model", inference_dir / "model.py")
    finally:
        for name, previous in saved.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous
    return module


def build_reference_model(
    checkpoint_dir: str | Path,
    *,
    tokenizer=None,
    max_seq_len: int = 2048,
    max_batch_size: int = 1,
) -> ReferenceModel:
    """Construct the reference model on ``meta`` with BF16 weights."""
    checkpoint = Path(checkpoint_dir)
    module = import_reference_module(checkpoint / "inference")
    module.Linear = CalibrationLinear
    module.ColumnParallelLinear = CalibrationLinear
    module.RowParallelLinear = CalibrationLinear

    config = json.loads((checkpoint / "inference" / "config.json").read_text())
    config.update(
        dtype="bf16",
        expert_dtype=None,
        max_batch_size=max_batch_size,
        max_seq_len=max_seq_len,
    )
    args = module.ModelArgs(**config)

    # The reference builds ``wo_a`` and some projections in BF16 regardless of
    # the default dtype, so the whole calibration model is built in BF16.
    previous_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("meta"):
            model = module.Transformer(args, tokenizer=tokenizer)
    finally:
        torch.set_default_dtype(previous_dtype)
    _materialize_buffers(model, module, args)

    weight_map = json.loads((checkpoint / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    reference = ReferenceModel(
        module=module,
        args=args,
        model=model,
        checkpoint=checkpoint,
        weight_map=weight_map,
    )
    module.shared_attn = reference.shared
    _pin_index_builders(module)
    for layer_id in args.engram_layer_ids:
        model.layers[layer_id].engram.embed = LazyEngramTable(
            checkpoint, f"layers.{layer_id}.engram.embed"
        )
    return reference


def _pin_index_builders(module: types.ModuleType) -> None:
    """Make the cached attention index tables follow the resident block's device.

    The reference builds and caches these tables without a device argument, so
    they land on CPU even when the block runs elsewhere.
    """
    for name in ("get_window_topk_idxs", "get_dspark_topk_idxs"):
        original = getattr(module, name)

        def builder(*args, _original=original, **kwargs):
            return _original(*args, **kwargs).to(module.shared_attn.device)

        setattr(module, name, builder)


def _materialize_buffers(
    model: torch.nn.Module, module: types.ModuleType, args
) -> None:
    """Recreate the small non-parameter buffers that ``meta`` left uninitialized."""
    # Cached tables computed under ``meta`` hold meta tensors.
    for value in list(vars(module).values()):
        clear = getattr(value, "cache_clear", None)
        if callable(clear):
            clear()

    for sub in model.modules():
        for name, buffer in list(sub.named_buffers(recurse=False)):
            if name == "freqs_cis":
                compressed = getattr(sub, "compress_ratio", 0)
                original, theta = (
                    (args.original_seq_len, args.compress_rope_theta)
                    if compressed
                    else (0, args.rope_theta)
                )
                value = module.precompute_freqs_cis(
                    sub.rope_head_dim,
                    args.max_seq_len,
                    original,
                    theta,
                    args.rope_factor,
                    args.beta_fast,
                    args.beta_slow,
                )
            elif "score_state" in name:
                value = torch.full(buffer.shape, -torch.inf, dtype=buffer.dtype)
            else:
                value = torch.zeros(buffer.shape, dtype=buffer.dtype)
            # A cached table is a non-leaf view; buffers must be plain leaves.
            sub.register_buffer(name, value.clone())


def decode_checkpoint_tensor(
    reference: ReferenceModel, name: str, device: str | torch.device = "cpu"
) -> torch.Tensor:
    """Load one checkpoint tensor, decoding MXFP4/MXFP8 storage to BF16 on ``device``.

    Decoding on the target device keeps a slow CPU dequantize out of the
    per-layer critical path; the raw FP4/FP8 bytes are what crosses the bus.
    """
    stems = [name]
    if (
        name.endswith(".weight")
        and f"{name[: -len('.weight')]}.scale" in reference.weight_map
    ):
        stems.append(f"{name[: -len('.weight')]}.scale")
    tensors = {}
    for tensor_name in stems:
        with safe_open(
            reference.checkpoint / reference.weight_map[tensor_name],
            framework="pt",
            device="cpu",
        ) as file:
            tensor = file.get_tensor(tensor_name)
        if tensor.dtype == torch.float8_e8m0fnu:
            # The dequantizer accepts raw E8M0 bytes.
            tensor = tensor.view(torch.uint8)
        tensors[tensor_name] = tensor.to(device)
    if len(tensors) == 1:
        return next(iter(tensors.values()))
    return MXFPDequantizer(dtype=torch.bfloat16).process(tensors)[name]


def _replace_parameters(module: torch.nn.Module, factory) -> None:
    """Swap every parameter of ``module`` for ``factory(name, parameter)``.

    Replacing the parameter object, rather than assigning to ``.data``, is what
    moves a parameter built on ``meta`` to a real device.
    """
    for owner_name, owner in module.named_modules():
        for name, parameter in list(owner.named_parameters(recurse=False)):
            owner._parameters[name] = torch.nn.Parameter(
                factory(f"{owner_name}.{name}" if owner_name else name, parameter),
                requires_grad=parameter.requires_grad,
            )


def hydrate_module(
    reference: ReferenceModel,
    module: torch.nn.Module,
    device: str | torch.device = "cpu",
) -> None:
    """Replace the ``meta`` parameters of ``module`` with decoded checkpoint values.

    Parameters are looked up by their name in the whole model, which is also
    their checkpoint name.
    """
    prefixes = {
        id(sub): f"{name}." if name else ""
        for name, sub in reference.model.named_modules()
    }
    prefix = prefixes.get(id(module), "")
    if not prefix and module is not reference.model:
        raise ValueError("module is not part of the reference model")

    def decoded(name: str, parameter: torch.nn.Parameter) -> torch.Tensor:
        return decode_checkpoint_tensor(reference, prefix + name, device).to(
            dtype=parameter.dtype
        )

    with torch.no_grad():
        _replace_parameters(module, decoded)
    _move_buffers(module, device)


def _move_buffers(module: torch.nn.Module, device: str | torch.device) -> None:
    """Move the buffers of ``module`` to ``device``.

    The rotary tables and the cache scratch buffers are created on CPU when the
    model is built; a block hydrated onto another device needs them there.
    """
    for sub in module.modules():
        for name, buffer in list(sub.named_buffers(recurse=False)):
            if buffer.device.type != torch.device(device).type:
                sub._buffers[name] = buffer.to(device)
        # The reference also caches the rotary table as a plain attribute of
        # its indexer; it is not a registered buffer but must follow as well.
        cached = getattr(sub, "freqs_cis", None)
        if (
            "freqs_cis" not in sub._buffers
            and isinstance(cached, torch.Tensor)
            and cached.device.type != torch.device(device).type
        ):
            sub.freqs_cis = cached.to(device)


def offload_module(module: torch.nn.Module) -> None:
    """Release the parameters of ``module`` back to ``meta`` and its buffers to CPU."""
    with torch.no_grad():
        _replace_parameters(
            module,
            lambda _, parameter: torch.empty(
                parameter.shape, dtype=parameter.dtype, device="meta"
            ),
        )
    _move_buffers(module, "cpu")
    for sub in module.modules():
        if isinstance(sub, LazyEngramTable):
            sub.clear_cache()


def embed_tokens(
    reference: ReferenceModel,
    input_ids: torch.Tensor,
    device: str | torch.device = "cpu",
):
    """Expand token embeddings into the ``hc_mult`` residual copies.

    Returns the initial residual stream and the identity mixing weights that
    the first block consumes.
    """
    embed = reference.model.embed
    hydrate_module(reference, embed, device)
    # One unpadded sequence of shape ``[seq]`` per sample.
    hidden = embed(input_ids.reshape(1, -1).to(device))
    offload_module(embed)
    hidden = hidden.unsqueeze(2).repeat(1, 1, reference.args.hc_mult, 1)
    pre_mix = hidden.new_zeros(
        hidden.size(0), hidden.size(1), reference.args.hc_mult, dtype=torch.float32
    )
    pre_mix[:, :, 0] = 1.0
    return hidden, pre_mix


def load_calibration_ids(
    tokenizer,
    jsonl_path: str | Path,
    *,
    num_samples: int | None = None,
    max_seq_len: int = 2048,
) -> list[torch.Tensor]:
    """Render text-only ``messages`` records with the chat template.

    Each record is ``{"id", "messages": [{"role", "content"}], ...}``. Assistant
    turns are dropped and a generation prompt is appended, so every sample is a
    prefill. Image content blocks are rejected: the vision path of the reference
    implementation is not wired up for calibration yet.
    """
    prompts = []
    with open(jsonl_path, encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            messages = []
            for message in record["messages"]:
                if message["role"] == "assistant":
                    continue
                if not isinstance(message["content"], str):
                    raise ValueError(
                        f"{record.get('id')}: image content is not supported "
                        "for calibration; use a text-only profile such as "
                        "text_quick_192.jsonl"
                    )
                messages.append(
                    {"role": message["role"], "content": message["content"]}
                )
            prompts.append(
                tokenizer.apply_chat_template(
                    messages, add_generation_prompt=True, tokenize=False
                )
            )
            if num_samples is not None and len(prompts) == num_samples:
                break
    if not prompts:
        raise ValueError(f"no calibration samples found in {jsonl_path}")
    # The reference forward takes one unpadded sequence at a time.
    return [
        tokenizer(prompt, return_tensors="pt")["input_ids"][0, :max_seq_len]
        for prompt in prompts
    ]
