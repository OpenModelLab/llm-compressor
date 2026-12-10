# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# This file is a part of the vllm-ascend project.
"""Layer-wise streaming driver for the DeepSeek-V4.1-Flash W4A8C8 recipe.

The backbone is processed one block at a time, in recipe order, while every
calibration sample advances with it:

1. hydrate the block (decode its MXFP weights to BF16 on the device);
2. QuaRot: fuse norm gains and rotate weights in place;
3. run the block on every sample with recorders on the ``w2`` inputs of the
   experts and on the consumers of ``attn_norm``/``attn.q_norm``;
4. FlexAWQ-SSZ on each routed expert and FlexSmoothQuant on the two norms;
5. quantize the in-scope weights and write the block;
6. run the block again so the next block sees rotated, smoothed float outputs.

Only one block is resident at a time. Outputs are computed with float weights,
as in the reference msModelSlim recipe: quantization error is not propagated
between layers.
"""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from llmcompressor.modeling.deepseek_v41 import reference_model, smoothing, transforms
from llmcompressor.modeling.deepseek_v41.export import (
    KEEP_DTYPE,
    CheckpointWriter,
    QuantScope,
)
from llmcompressor.modeling.deepseek_v41.reference_model import ReferenceModel


@dataclass
class PipelineOptions:
    """What the driver applies and how it stores the result."""

    device: str = "cpu"
    rotate: bool = True
    smooth_experts: bool = True
    smooth_norms: bool = True
    expert_format: str = "int-quantized"
    expert_step: int = 50
    search_step: int = 10
    search_tokens: int = 8192
    engram_mode: str = "copy"


@dataclass
class LayerReport:
    layer: int
    experts_smoothed: int
    expert_alpha: list[float | None] = field(default_factory=list)
    attn_norm: dict | None = None
    query_norm: dict | None = None


def _forward_block(
    reference: ReferenceModel,
    block,
    hidden: torch.Tensor,
    pre_mix: torch.Tensor,
    key,
    engram_hashes,
    inverse_stream,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run one block for one sample, applying its Engram layer first.

    ``inverse_stream`` is ``None`` for an unrotated model; otherwise the Engram
    gate is evaluated in the original basis.
    """
    reference.shared.key = key
    try:
        if block.engram is not None:
            hashes = engram_hashes[:, :, block.engram.layer_hash_index, :].to(
                hidden.device
            )
            if inverse_stream is None:
                hidden = block.engram(hidden, hashes, None)
            else:
                hidden = transforms.engram_forward(
                    block.engram, hidden, hashes, inverse_stream
                )
        return block(hidden, 0, pre_mix, None)
    finally:
        # The block has finished reading and writing the caches it shares with
        # later blocks; keep this sample's copies before the buffers are reused.
        reference.shared.seal()


def _norm_consumers(attn) -> list:
    """The consumers of ``attn_norm`` whose weights the smoothing rescales."""
    consumers = [attn.wq_a, attn.wkv]
    if attn.compressor is not None:
        consumers.append(attn.compressor.wkv)
        if hasattr(attn.compressor, "wgate"):
            consumers.append(attn.compressor.wgate)
    if attn.indexer is not None:
        consumers.append(attn.indexer.weights_proj)
    return consumers


def _smooth_block(
    block,
    reference: ReferenceModel,
    states: list,
    engram_hashes: list,
    options: PipelineOptions,
    inverse_stream,
):
    """Collect activations on the block and apply both smoothings."""
    experts = [expert for expert in block.ffn.experts if expert is not None]
    recorders: list[tuple] = []
    if options.smooth_experts:
        recorders += [
            (smoothing.ActivationRecorder(), expert.w2, None) for expert in experts
        ]
    if options.smooth_norms:
        recorders += [
            (smoothing.ActivationRecorder(), block.attn.wq_a, "attn_norm"),
            (smoothing.ActivationRecorder(), block.attn.wq_b, "query_norm"),
        ]
    handles = [
        module.register_forward_pre_hook(recorder) for recorder, module, _ in recorders
    ]
    with torch.no_grad():
        for key, (hidden, pre_mix) in enumerate(states):
            _forward_block(
                reference,
                block,
                hidden.to(options.device),
                pre_mix.to(options.device),
                key,
                engram_hashes,
                inverse_stream,
            )
    for handle in handles:
        handle.remove()

    report = LayerReport(layer=block.layer_id, experts_smoothed=0)
    if options.smooth_experts:
        for (recorder, _, _), expert in zip(recorders[: len(experts)], experts):
            result = smoothing.smooth_up_down(
                expert.w3,
                expert.w2,
                recorder.concatenated(),
                search_step=options.search_step,
            )
            report.expert_alpha.append(result["alpha"])
            report.experts_smoothed += result["alpha"] is not None
    if options.smooth_norms:
        attn = block.attn
        attn_recorder = next(
            recorder for recorder, _, kind in recorders if kind == "attn_norm"
        )
        report.attn_norm = _summarise(
            smoothing.smooth_norm_linear(
                block.attn_norm,
                _norm_consumers(attn),
                attn_recorder.concatenated(),
                search_tokens=options.search_tokens,
            )
        )
        query_recorder = next(
            recorder for recorder, _, kind in recorders if kind == "query_norm"
        )
        query_consumers = [attn.wq_b] + (
            [attn.indexer.wq_b] if attn.indexer is not None else []
        )
        report.query_norm = _summarise(
            smoothing.smooth_norm_linear(
                attn.q_norm,
                query_consumers,
                query_recorder.concatenated(),
                search_tokens=options.search_tokens,
            )
        )
    return report


def _summarise(result: dict) -> dict:
    return {"alpha": result["alpha"], "beta": result["beta"], "loss": result["loss"]}


def _write_block(
    block, layer_id: int, scope: QuantScope, writer: CheckpointWriter
) -> None:
    """Quantize the in-scope weights of a block and write all of its tensors."""
    for name, parameter in block.named_parameters():
        full = f"layers.{layer_id}.{name}"
        module_name = full[: -len(".weight")]
        if name.endswith(".weight") and scope.scheme_for(module_name) is not None:
            writer.add_module(scope, module_name, parameter, dtype=torch.bfloat16)
        elif KEEP_DTYPE.search(name) or name.endswith("attn_sink"):
            # Mixing coefficients and router biases keep the reference's FP32.
            writer.add(full, parameter)
        else:
            # Every other float tensor is stored in BF16, as in the reference recipe.
            writer.add(full, parameter.to(torch.bfloat16))


def _write_top_level(
    reference: ReferenceModel,
    writer: CheckpointWriter,
    options: PipelineOptions,
    stream,
    args,
) -> None:
    """Decode, transform and write every tensor outside the backbone blocks.

    ``*.scale`` tensors only accompany MXFP weights and are consumed by the
    decoder. ``norm.weight`` is folded into the head. The draft keeps unrotated
    copies of the embedding and the head under the names the vLLM-Ascend DSpark
    loader reads when the checkpoint carries a rotation.
    """
    last_draft = f"mtp.{args.n_mtp_layers - 1}"
    rotate = options.rotate
    written: set[str] = set()
    for name in reference.weight_map:
        if name.startswith("layers.") or name.endswith(".scale") or name in written:
            continue
        tensor = reference_model.decode_checkpoint_tensor(reference, name).to(
            torch.bfloat16
        )
        if name == "norm.weight":
            continue
        if name == "embed.weight":
            writer.add("mtp.0.embed.weight", tensor)
            if rotate:
                tensor = transforms.rotate_embedding(tensor, stream)
        elif name == "head.weight":
            writer.add(f"{last_draft}.head.weight", tensor)
            if rotate:
                gain = reference_model.decode_checkpoint_tensor(
                    reference, "norm.weight"
                )
                tensor = transforms.rotate_head(tensor, gain, stream)
        elif rotate and name == "mtp.0.main_proj.weight":
            tensor = transforms.rotate_main_proj(tensor, stream)
        elif rotate and name == "aligner.w2.weight":
            bias_name = "aligner.w2.bias"
            bias = None
            if bias_name in reference.weight_map:
                bias = reference_model.decode_checkpoint_tensor(
                    reference, bias_name
                ).to(torch.bfloat16)
                written.add(bias_name)
            tensor, rotated_bias = transforms.rotate_aligner_output(
                tensor, bias, stream
            )
            if rotated_bias is not None:
                writer.add(bias_name, rotated_bias)
        elif rotate and name.startswith("image_"):
            tensor = transforms.right_rotate(tensor, stream)
        writer.add(name, tensor)


def _copy_engram_tables(reference: ReferenceModel, writer: CheckpointWriter) -> None:
    for layer_id in reference.args.engram_layer_ids:
        for suffix in ("weight", "scale"):
            name = f"layers.{layer_id}.engram.embed.{suffix}"
            with safe_open(
                reference.checkpoint / reference.weight_map[name],
                framework="pt",
                device="cpu",
            ) as file:
                writer.add(name, file.get_tensor(name))


def run_pipeline(
    reference: ReferenceModel,
    calibration_ids: list[torch.Tensor],
    save_dir: str | Path,
    options: PipelineOptions,
    tokenizer=None,
) -> dict:
    """Produce a W4A8/W8A8 compressed-tensors checkpoint from the official weights."""
    args = reference.args
    scope = QuantScope(
        expert_format=options.expert_format, expert_step=options.expert_step
    )
    writer = CheckpointWriter(save_dir)
    stream = transforms.make_stream_rotation(args.dim)
    query = transforms.make_query_rotation(args.q_lora_rank)
    inverse_stream = transforms.inverse(stream) if options.rotate else None
    reference.shared.device = options.device
    rotation_config = dict(transforms.ROTATION_CONFIG) if options.rotate else None

    states = [
        reference_model.embed_tokens(reference, ids, "cpu") for ids in calibration_ids
    ]
    engram_hashes = _engram_hashes(reference, calibration_ids, tokenizer)

    reports = []
    for block in reference.model.layers:
        reference_model.hydrate_module(reference, block, options.device)
        if options.rotate:
            transforms.rotate_block(block, stream, query)
        if options.smooth_experts or options.smooth_norms:
            reports.append(
                _smooth_block(
                    block, reference, states, engram_hashes, options, inverse_stream
                )
            )
        _write_block(block, block.layer_id, scope, writer)
        with torch.no_grad():
            states = [
                tuple(
                    tensor.to("cpu")
                    for tensor in _forward_block(
                        reference,
                        block,
                        hidden.to(options.device),
                        pre_mix.to(options.device),
                        key,
                        engram_hashes,
                        inverse_stream,
                    )
                )
                for key, (hidden, pre_mix) in enumerate(states)
            ]
        reference_model.offload_module(block)

    _write_top_level(reference, writer, options, stream, args)
    if options.engram_mode == "copy":
        _copy_engram_tables(reference, writer)

    model_config = json.loads((reference.checkpoint / "config.json").read_text())
    model_config["quantization_config"] = scope.quantization_config()
    if rotation_config is not None:
        model_config["engram_rotation_config"] = rotation_config
        optional = writer.save_dir / "optional"
        optional.mkdir(exist_ok=True)
        save_file(
            {"global_rotation": stream.to_dense().contiguous()},
            str(optional / "quarot.safetensors"),
        )
    writer.finish(model_config)

    report = {"options": asdict(options), "layers": [asdict(item) for item in reports]}
    (writer.save_dir / "calibration_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    return report


def _engram_hashes(
    reference: ReferenceModel, calibration_ids: list[torch.Tensor], tokenizer
):
    """The n-gram hash ids of every sample, or ``None`` when the model has no Engram."""
    if reference.model.engram_layout is None:
        return None
    if reference.model.engram_hash is None:
        reference.model.engram_hash = reference.module.NgramHashState(
            reference.args, reference.model.engram_layout, tokenizer
        )
    with torch.no_grad():
        return [
            reference.model.engram_hash(ids.unsqueeze(0), 0, None)[0]
            for ids in calibration_ids
        ]
