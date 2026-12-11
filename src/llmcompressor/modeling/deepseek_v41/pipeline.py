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
import shutil
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from time import perf_counter

import torch
from loguru import logger
from safetensors.torch import save_file

from llmcompressor.modeling.deepseek_v41 import reference_model, smoothing, transforms
from llmcompressor.modeling.deepseek_v41.export import (
    KEEP_DTYPE,
    ROTATION_FILE,
    CheckpointWriter,
    QuantScope,
)
from llmcompressor.modeling.deepseek_v41.reference_model import ReferenceModel


@dataclass
class PipelineOptions:
    """Calibration device and search budget."""

    device: str = "cpu"
    expert_step: int = 50
    search_step: int = 10
    search_tokens: int = 8192


@dataclass
class LayerReport:
    layer: int
    experts_smoothed: int
    expert_alpha: list[float | None] = field(default_factory=list)
    attn_norm: dict | None = None
    query_norm: dict | None = None


@contextmanager
def _time_stage(stage: str, device: torch.device):
    started = perf_counter()
    yield
    if device.type == "npu":
        torch.npu.synchronize(device)
    logger.info("DeepSeek V4.1 {} finished in {:.2f}s", stage, perf_counter() - started)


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

    The Engram gate is evaluated in the original basis.
    """
    reference.shared.key = key
    try:
        if block.engram is not None:
            hashes = engram_hashes[key][:, :, block.engram.layer_hash_index, :].to(
                hidden.device
            )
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
    attn = block.attn
    attn_recorder, query_recorder = (
        smoothing.ActivationRecorder(),
        smoothing.ActivationRecorder(),
    )
    expert_inputs = [smoothing.ActivationRecorder() for _ in experts]
    expert_ups = [
        smoothing.ActivationRecorder() if expert.swiglu_limit > 0 else None
        for expert in experts
    ]
    handles = [
        attn.wq_a.register_forward_pre_hook(attn_recorder),
        attn.wq_b.register_forward_pre_hook(query_recorder),
    ]
    for expert, recorder, up_recorder in zip(experts, expert_inputs, expert_ups):
        handles.append(expert.w2.register_forward_pre_hook(recorder))
        if up_recorder is not None:
            handles.append(expert.w3.register_forward_hook(up_recorder.record_output))
    try:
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
    finally:
        for handle in handles:
            handle.remove()

    report = LayerReport(layer=block.layer_id, experts_smoothed=0)
    for expert, recorder, up_recorder in zip(experts, expert_inputs, expert_ups):
        result = smoothing.smooth_up_down(
            expert.w3,
            expert.w2,
            recorder.concatenated(),
            search_step=options.search_step,
            up_outputs=up_recorder.concatenated() if up_recorder is not None else None,
            swiglu_limit=expert.swiglu_limit,
        )
        report.expert_alpha.append(result["alpha"])
        report.experts_smoothed += result["alpha"] is not None
    report.attn_norm = _summarise(
        smoothing.smooth_norm_linear(
            block.attn_norm,
            _norm_consumers(attn),
            attn_recorder.concatenated(),
            search_tokens=options.search_tokens,
        )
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
        elif (
            not parameter.is_floating_point()
            or KEEP_DTYPE.search(name)
            or name.endswith("attn_sink")
        ):
            # Mixing coefficients and router biases keep the reference's FP32.
            writer.add(full, parameter)
        else:
            # Every other float tensor is stored in BF16, as in the reference recipe.
            writer.add(full, parameter.to(torch.bfloat16))


def _write_top_level(
    reference: ReferenceModel,
    writer: CheckpointWriter,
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
    written: set[str] = set()
    for name in reference.weight_map:
        if name.startswith("layers.") or name.endswith(".scale") or name in written:
            continue
        tensor = reference_model.decode_checkpoint_tensor(reference, name)
        if tensor.is_floating_point() and not KEEP_DTYPE.search(name):
            tensor = tensor.to(torch.bfloat16)
        if name == "norm.weight":
            tensor = torch.ones_like(tensor)
        elif name == "embed.weight":
            if args.n_mtp_layers and "mtp.0.embed.weight" not in reference.weight_map:
                writer.add("mtp.0.embed.weight", tensor)
            tensor = transforms.rotate_embedding(tensor, stream)
        elif name == "head.weight":
            if (
                args.n_mtp_layers
                and f"{last_draft}.head.weight" not in reference.weight_map
            ):
                writer.add(f"{last_draft}.head.weight", tensor)
            gain = reference_model.decode_checkpoint_tensor(reference, "norm.weight")
            tensor = transforms.rotate_head(tensor, gain, stream).to(tensor.dtype)
        elif name == "mtp.0.main_proj.weight":
            tensor = transforms.rotate_main_proj(tensor, stream)
        elif name == "aligner.w2.weight":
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
        elif name.startswith("image_"):
            tensor = transforms.right_rotate(tensor, stream)
        writer.add(name, tensor)


def run_pipeline(
    reference: ReferenceModel,
    calibration_ids: list[torch.Tensor],
    save_dir: str | Path,
    options: PipelineOptions,
    tokenizer=None,
) -> dict:
    """Produce a W4A8/W8A8 compressed-tensors checkpoint from the official weights."""
    args = reference.args
    if not calibration_ids or any(ids.numel() == 0 for ids in calibration_ids):
        raise ValueError("calibration requires non-empty token sequences")
    scope = QuantScope(expert_step=options.expert_step)
    writer = CheckpointWriter(save_dir)
    device = torch.device(options.device)
    stream = transforms.make_stream_rotation(args.dim)
    query = transforms.make_query_rotation(args.q_lora_rank)
    inverse_stream = transforms.inverse(stream)
    reference.shared.device = options.device
    logger.info(
        "DeepSeek V4.1 calibration device={} software_mxfp={} layers={}",
        device,
        reference.software_mxfp,
        args.n_layers,
    )

    with torch.no_grad():
        embed = reference.model.embed
        reference_model.hydrate_module(reference, embed, "cpu")
        embed.weight.copy_(transforms.rotate_embedding(embed.weight, stream))
        states = [
            reference_model.embed_tokens(reference, ids) for ids in calibration_ids
        ]
        reference_model.offload_module(embed)
    engram_hashes = _engram_hashes(reference, calibration_ids)

    reports = []
    for block in reference.model.layers:
        layer = f"layer {block.layer_id + 1}/{args.n_layers}"
        layer_started = perf_counter()
        logger.info("DeepSeek V4.1 {} started", layer)
        with _time_stage(f"{layer} hydrate", device):
            reference_model.hydrate_module(reference, block, device)
        with _time_stage(f"{layer} rotate", device):
            transforms.rotate_block(block, stream, query)
        with _time_stage(f"{layer} smooth", device):
            reports.append(
                _smooth_block(
                    block, reference, states, engram_hashes, options, inverse_stream
                )
            )
        with _time_stage(f"{layer} export", device):
            _write_block(block, block.layer_id, scope, writer)
        with _time_stage(f"{layer} forward", device), torch.no_grad():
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
        logger.info(
            "DeepSeek V4.1 {} total {:.2f}s", layer, perf_counter() - layer_started
        )

    _write_top_level(reference, writer, stream, args)
    if tokenizer is not None:
        tokenizer.save_pretrained(writer.save_dir)
    for name in (
        "generation_config.json",
        "processor_config.json",
        "preprocessor_config.json",
    ):
        source = reference.checkpoint / name
        if source.is_file():
            shutil.copyfile(source, writer.save_dir / name)

    model_config = json.loads((reference.checkpoint / "config.json").read_text())
    model_config["quantization_config"] = scope.quantization_config()
    model_config["engram_rotation_config"] = dict(transforms.ROTATION_CONFIG)
    rotation_path = writer.save_dir / ROTATION_FILE
    rotation_path.parent.mkdir()
    save_file(
        {"global_rotation": stream.to_dense().contiguous()},
        str(rotation_path),
    )
    if args.engram_layer_ids:
        logger.info("DeepSeek V4.1 Engram export started")
        with _time_stage("Engram export", torch.device("cpu")):
            writer.copy_engram_tables(
                reference.checkpoint, reference.weight_map, args.engram_layer_ids
            )
    writer.finish(model_config)

    report = {
        "options": {**asdict(options), "software_mxfp": reference.software_mxfp},
        "layers": [asdict(item) for item in reports],
    }
    (writer.save_dir / "calibration_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    return report


def _engram_hashes(reference: ReferenceModel, calibration_ids: list[torch.Tensor]):
    """The n-gram hash ids of every sample, or ``None`` when the model has no Engram."""
    if reference.model.engram_layout is None:
        return None
    with torch.no_grad():
        return [
            reference.model.engram_hash(ids.unsqueeze(0), 0, None)
            for ids in calibration_ids
        ]
