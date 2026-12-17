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

The weights of a layer are read and host-decoded by several threads, and
those of the next layer are read while the current one is processed. The
per-expert searches and INT4 quantizations are independent of each other and
of the forward passes; they are sent to worker processes on other devices
when ``PipelineOptions.expert_devices`` lists any.
"""

import importlib
import json
import multiprocessing
import queue as queue_module
import shutil
import traceback
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, field
from io import BytesIO
from itertools import count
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
    quantized_state,
)
from llmcompressor.modeling.deepseek_v41.reference_model import ReferenceModel

# Jobs a worker process may have queued or running at once.
_JOBS_PER_WORKER = 2
# Host memory kept free besides the prefetched weights of the next layer.
_PREFETCH_HEADROOM_BYTES = 8 * 1024**3
_EXHAUSTED = object()


@dataclass
class PipelineOptions:
    """Calibration devices, loading parallelism and search budgets.

    ``device`` runs the forward passes. ``expert_devices`` lists other
    devices, one worker process each, that run the per-expert searches and
    INT4 quantizations; the work stays on ``device`` when it is empty.
    ``load_workers`` threads read and host-decode the weights of a layer, and
    ``prefetch`` does that for the next layer while the current one is
    processed. ``min_expert_tokens`` is the smallest number of calibration
    rows an expert must receive to be smoothed: an expert below it keeps its
    weights and is reported with a null alpha. Its count is still reported.
    "full" reranks the w2 shortlist with all three projections at expert_step.
    """

    device: str = "cpu"
    expert_step: int = 50
    search_step: int = 10
    search_tokens: int = 8192
    load_workers: int = 8
    prefetch: bool = True
    expert_devices: tuple[str, ...] = ()
    min_expert_tokens: int = 1
    expert_search: str = "w2"
    expert_int8_layers: tuple[int, ...] = ()


@dataclass
class LayerReport:
    layer: int
    experts_smoothed: int
    expert_alpha: list[float | None] = field(default_factory=list)
    # Calibration rows that reached each routed expert in the search forward.
    expert_tokens: list[int] = field(default_factory=list)
    expert_rerank: list[dict | None] = field(default_factory=list)
    attn_norm: dict | None = None
    query_norm: dict | None = None


@contextmanager
def _time_stage(stage: str, device: torch.device):
    started = perf_counter()
    yield
    if device.type == "npu":
        torch.npu.synchronize(device)
    logger.info("DeepSeek V4.1 {} finished in {:.2f}s", stage, perf_counter() - started)


def _convert(value, to_bytes: bool):
    """Serialize tensors to bytes, or restore them, in lists, tuples and dicts."""

    def convert(item):
        if isinstance(item, torch.Tensor):
            if to_bytes:
                buffer = BytesIO()
                torch.save(item.detach().cpu(), buffer)
                return buffer.getvalue()
            return item
        if not to_bytes and isinstance(item, bytes):
            return torch.load(BytesIO(item), weights_only=True)
        if isinstance(item, dict):
            return {key: convert(nested) for key, nested in item.items()}
        if isinstance(item, list):
            return [convert(nested) for nested in item]
        if isinstance(item, tuple):
            return tuple(convert(nested) for nested in item)
        return item

    return convert(value)


def _search_expert(
    device, activations, weight, up_outputs, search_step, swiglu_limit, full
):
    """Worker job: search the ``up-down`` scale of one expert on ``device``."""
    weight = weight.to(device)
    activations = activations.to(device, torch.float32)
    coarse = smoothing.search_up_down(
        activations,
        weight.float(),
        search_step=search_step,
        up_outputs=up_outputs,
        swiglu_limit=swiglu_limit,
    )
    if full is None:
        return coarse
    x, routes, w1, w3, expert_step = full
    return smoothing.rerank_expert(
        coarse,
        activations,
        weight,
        x,
        routes,
        w1.to(device),
        w3.to(device),
        swiglu_limit,
        expert_step,
    )


def _quantize_expert(device, module_name, weight, scheme):
    """Worker job: quantize and pack one expert weight on ``device``."""
    return quantized_state(module_name, weight.to(device), scheme)


def _expert_worker(device, jobs, results):
    """Take ``(ticket, function, arguments)`` from ``jobs`` until it is told to stop.

    Each job is decoded, run as ``function(device, *arguments)`` and its
    result is put back on ``results``.
    """
    if device.startswith("npu"):
        import torch_npu  # noqa: F401 -- registers the npu backend

        torch.npu.set_device(torch.device(device))
    while True:
        ticket, path, arguments = jobs.get()
        if path is None:
            return
        try:
            module_name, _, name = path.rpartition(".")
            function = getattr(importlib.import_module(module_name), name)
            value = function(device, *_convert(arguments, to_bytes=False))
            results.put((ticket, True, _convert(value, to_bytes=True)))
        except Exception:  # noqa: BLE001 -- the traceback is reported in the parent
            results.put((ticket, False, traceback.format_exc()))


class ExpertWorkers:
    """Worker processes that run per-expert jobs, one process per device.

    Every worker owns one device and takes its next job from a shared queue,
    so the experts of a layer spread themselves over the devices. Tensors
    cross the process boundary as serialized bytes: no shared memory or file
    descriptor is passed, so a long run cannot run out of either.
    """

    def __init__(self, devices):
        if not devices:
            raise ValueError("ExpertWorkers needs at least one device")
        context = multiprocessing.get_context("spawn")
        self._jobs = context.Queue()
        self._results = context.Queue()
        self._processes = [
            context.Process(
                target=_expert_worker,
                args=(device, self._jobs, self._results),
                daemon=True,
            )
            for device in devices
        ]
        for process in self._processes:
            process.start()
        self._tickets = count()
        self._finished: dict[int, tuple[bool, object]] = {}

    def _submit(self, function, arguments) -> int:
        ticket = next(self._tickets)
        path = f"{function.__module__}.{function.__name__}"
        self._jobs.put((ticket, path, _convert(arguments, True)))
        return ticket

    def _collect(self, ticket: int):
        """Wait for the result of ``ticket``; a failed job raises in this process."""
        while ticket not in self._finished:
            try:
                done, ok, payload = self._results.get(timeout=10)
            except queue_module.Empty:
                if all(not process.is_alive() for process in self._processes):
                    raise RuntimeError(
                        "every expert worker process has exited"
                    ) from None
                continue
            self._finished[done] = (ok, payload)
        ok, payload = self._finished.pop(ticket)
        if not ok:
            raise RuntimeError(f"an expert worker failed:\n{payload}")
        return _convert(payload, to_bytes=False)

    def map(self, function, jobs):
        """Yield ``function(device, *job)`` per job, in order, as workers finish them.

        At most a few jobs per worker are queued, which bounds the tensors
        waiting to be sent.
        """
        jobs = iter(jobs)
        tickets = deque()
        limit = _JOBS_PER_WORKER * len(self._processes)
        while True:
            while len(tickets) < limit:
                job = next(jobs, _EXHAUSTED)
                if job is _EXHAUSTED:
                    break
                tickets.append(self._submit(function, job))
            if not tickets:
                return
            yield self._collect(tickets.popleft())

    def close(self) -> None:
        for _ in self._processes:
            self._jobs.put((-1, None, None))
        for process in self._processes:
            process.join(timeout=60)
            if process.is_alive():
                process.terminate()
        self._jobs.close()
        self._results.close()

    def __enter__(self):
        return self

    def __exit__(self, *exception):
        self.close()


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


class _ExpertRowCount:
    """Keep coverage statistics without copying activations for INT8 experts."""

    def __init__(self):
        self.rows = 0

    def __call__(self, module, args):
        self.rows += args[0].numel() // args[0].shape[-1]

    def row_count(self):
        return self.rows


class _RoutedInputs:
    """Capture the exact rows and router weights passed to one routed expert."""

    def __init__(self):
        self.inputs = smoothing.ActivationRecorder()
        self.routes = smoothing.ActivationRecorder()

    def __call__(self, module, args, kwargs):
        x = args[0]
        weights = args[1] if len(args) > 1 else kwargs.get("weights")
        self.inputs.record(x)
        if weights is None:
            weights = x.new_ones((x.shape[0], 1))
        self.routes.record(weights.reshape(-1, 1))


def _search_experts(
    experts, expert_inputs, expert_ups, routed, options: PipelineOptions, workers
):
    """The search result of each expert, or ``None`` where it is not smoothed.

    With worker processes, each expert's search runs on a worker device and
    the scale and diagnostics come back; the weights are then smoothed on the
    calibration device. An expert that received fewer than
    ``options.min_expert_tokens`` calibration rows is left unsmoothed, since
    the scale searched from so few rows is unreliable.
    """
    due = [
        recorder.row_count() >= options.min_expert_tokens for recorder in expert_inputs
    ]

    def weight(module):
        tensor = module.weight.detach()
        return tensor.cpu() if workers is not None else tensor

    def jobs():
        for active, expert, recorder, up_recorder, route in zip(
            due, experts, expert_inputs, expert_ups, routed
        ):
            if not active:
                continue
            full = None
            if route is not None:
                full = (
                    route.inputs.concatenated(),
                    route.routes.concatenated(),
                    weight(expert.w1),
                    weight(expert.w3),
                    options.expert_step,
                )
            yield (
                recorder.concatenated(),
                weight(expert.w2),
                up_recorder.concatenated() if up_recorder is not None else None,
                options.search_step,
                expert.swiglu_limit,
                full,
            )

    if workers is None:
        results = (_search_expert(options.device, *job) for job in jobs())
    else:
        results = iter(workers.map(_search_expert, jobs()))
    return [next(results) if active else None for active in due]


def _smooth_block(
    block,
    reference: ReferenceModel,
    states: list,
    engram_hashes: list,
    options: PipelineOptions,
    inverse_stream,
    workers=None,
):
    """Collect activations on the block and apply both smoothings."""
    experts = [expert for expert in block.ffn.experts if expert is not None]
    attn = block.attn
    attn_recorder, query_recorder = (
        smoothing.ActivationRecorder(),
        smoothing.ActivationRecorder(),
    )
    int8 = block.layer_id in options.expert_int8_layers
    recorder_type = _ExpertRowCount if int8 else smoothing.ActivationRecorder
    expert_inputs = [recorder_type() for _ in experts]
    routed = [
        _RoutedInputs() if not int8 and options.expert_search == "full" else None
        for _ in experts
    ]
    expert_ups = [
        smoothing.ActivationRecorder() if not int8 and expert.swiglu_limit > 0 else None
        for expert in experts
    ]
    handles = [
        attn.wq_a.register_forward_pre_hook(attn_recorder),
        attn.wq_b.register_forward_pre_hook(query_recorder),
    ]
    for expert, recorder, up_recorder, route in zip(
        experts, expert_inputs, expert_ups, routed
    ):
        if route is not None:
            handles.append(expert.register_forward_pre_hook(route, with_kwargs=True))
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
    searched = (
        [None] * len(experts)
        if int8
        else _search_experts(
            experts, expert_inputs, expert_ups, routed, options, workers
        )
    )
    for expert, result, recorder in zip(experts, searched, expert_inputs):
        report.expert_alpha.append(result["alpha"] if result else None)
        report.expert_tokens.append(recorder.row_count())
        if options.expert_search == "full":
            report.expert_rerank.append(result["rerank"] if result else None)
        if result is not None:
            smoothing.apply_up_down(
                expert.w3,
                expert.w2,
                expert.w2.weight.detach().float(),
                result["scale"],
            )
            report.experts_smoothed += 1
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
    block,
    layer_id: int,
    scope: QuantScope,
    writer: CheckpointWriter,
    workers: ExpertWorkers | None = None,
) -> None:
    """Quantize the in-scope weights of a block and write all of its tensors.

    With worker processes, the INT4 expert weights are quantized and packed
    there; they are written in the same order as without workers, so the
    shards are laid out the same way.
    """
    named = list(block.named_parameters())

    def int4_matrices():
        """``(module name, weight, scheme)`` for each INT4 matrix, lazily."""
        for name, parameter in named:
            module_name = f"layers.{layer_id}.{name}"[: -len(".weight")]
            scheme = scope.scheme_for(module_name)
            if (
                name.endswith(".weight")
                and scheme is not None
                and scheme.weights.num_bits < 8
            ):
                yield module_name, parameter.detach().cpu(), scheme

    packed = {}
    if workers is not None:
        names = (matrix[0] for matrix in int4_matrices())
        packed = dict(zip(names, workers.map(_quantize_expert, int4_matrices())))

    for name, parameter in named:
        full = f"layers.{layer_id}.{name}"
        module_name = full[: -len(".weight")]
        if name.endswith(".weight") and module_name in packed:
            for tensor_name, tensor in packed[module_name].items():
                writer.add(tensor_name, tensor)
        elif name.endswith(".weight") and scope.scheme_for(module_name) is not None:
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


def _host_bytes_available():
    """Bytes of host memory available to this process, or ``None`` if unknown."""
    try:
        with open("/proc/meminfo", encoding="utf-8") as file:
            for line in file:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def _start_prefetch(reference, block, options: PipelineOptions, prefetch):
    """Read and host-decode ``block`` in the background, or ``None`` to not read ahead.

    The decoded weights stay in host memory until the block is hydrated, so
    the read-ahead is skipped when they would not leave the headroom free.
    """
    if block is None or prefetch is None:
        return None
    needed = reference_model.staged_module_bytes(block)
    available = _host_bytes_available()
    if available is not None and available < needed + _PREFETCH_HEADROOM_BYTES:
        logger.warning(
            "DeepSeek V4.1 layer {}/{} is not read ahead: {:.1f} GiB of host memory "
            "is free and its weights need about {:.1f} GiB plus {:.0f} GiB of headroom",
            block.layer_id + 1,
            reference.args.n_layers,
            available / 1024**3,
            needed / 1024**3,
            _PREFETCH_HEADROOM_BYTES / 1024**3,
        )
        return None
    return prefetch.submit(
        reference_model.stage_module, reference, block, options.load_workers
    )


def _finish_prefetch(prefetched, layer: str):
    """The weights read ahead for the next layer, once that read has finished."""
    if prefetched is None:
        return None
    waited = perf_counter()
    staged = prefetched.result()
    waited = perf_counter() - waited
    if waited > 1.0:
        logger.info(
            "DeepSeek V4.1 {} waited {:.2f}s for the next layer's weights",
            layer,
            waited,
        )
    return staged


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
    if options.min_expert_tokens < 1:
        raise ValueError("min_expert_tokens must be at least 1")
    if options.expert_search not in ("w2", "full"):
        raise ValueError("expert_search must be 'w2' or 'full'")
    selected = options.expert_int8_layers
    if len(set(selected)) != len(selected) or any(
        not isinstance(i, int) or isinstance(i, bool) or not 0 <= i < args.n_layers
        for i in selected
    ):
        raise ValueError(
            f"expert_int8_layers must contain unique layer IDs in [0, {args.n_layers})"
        )
    scope = QuantScope(expert_step=options.expert_step, expert_int8_layers=selected)
    writer = CheckpointWriter(save_dir)
    device = torch.device(options.device)
    stream = transforms.make_stream_rotation(args.dim)
    query = transforms.make_query_rotation(args.q_lora_rank)
    inverse_stream = transforms.inverse(stream)
    reference.shared.device = options.device
    logger.info(
        "DeepSeek V4.1 run device={} software_mxfp={} layers={} expert_search={}",
        device,
        reference.software_mxfp,
        args.n_layers,
        options.expert_search,
    )

    with torch.no_grad():
        embed = reference.model.embed
        reference_model.hydrate_module(
            reference, embed, "cpu", workers=options.load_workers
        )
        embed.weight.copy_(transforms.rotate_embedding(embed.weight, stream))
        states = [
            reference_model.embed_tokens(reference, ids) for ids in calibration_ids
        ]
        reference_model.offload_module(embed)
    engram_hashes = _engram_hashes(reference, calibration_ids)

    reports = []
    layers = reference.model.layers
    staged = None
    with ExitStack() as stack:
        workers = (
            stack.enter_context(ExpertWorkers(options.expert_devices))
            if options.expert_devices
            else None
        )
        prefetch = (
            stack.enter_context(
                ThreadPoolExecutor(1, thread_name_prefix="dsv41-prefetch")
            )
            if options.prefetch and len(layers) > 1
            else None
        )
        if workers is not None:
            logger.info(
                "DeepSeek V4.1 expert searches and INT4 quantization run on {}",
                options.expert_devices,
            )
        for index, block in enumerate(layers):
            layer = f"layer {block.layer_id + 1}/{args.n_layers}"
            layer_started = perf_counter()
            logger.info("DeepSeek V4.1 {} started", layer)
            with _time_stage(f"{layer} hydrate", device):
                reference_model.hydrate_module(
                    reference,
                    block,
                    device,
                    staged=staged,
                    workers=options.load_workers,
                )
            # The host copies of this layer's weights are on the device now.
            staged = None
            upcoming = layers[index + 1] if index + 1 < len(layers) else None
            prefetched = _start_prefetch(reference, upcoming, options, prefetch)
            with _time_stage(f"{layer} rotate", device):
                transforms.rotate_block(block, stream, query)
            with _time_stage(f"{layer} smooth", device):
                reports.append(
                    _smooth_block(
                        block,
                        reference,
                        states,
                        engram_hashes,
                        options,
                        inverse_stream,
                        workers,
                    )
                )
            with _time_stage(f"{layer} export", device):
                _write_block(block, block.layer_id, scope, writer, workers)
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
            staged = _finish_prefetch(prefetched, layer)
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
        # The device tuple is stored as a list, which is what the JSON holds.
        "options": {
            **asdict(options),
            "expert_devices": list(options.expert_devices),
            "expert_int8_layers": list(selected),
            "software_mxfp": reference.software_mxfp,
        },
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
