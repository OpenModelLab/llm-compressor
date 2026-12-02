"""
Scheduler-free variant of ``compressed_tensors.entrypoints.convert.convert_checkpoint``.

compressed_tensors schedules conversion jobs dynamically by sampling free
memory through ``torch.accelerator.memory.get_memory_info``. torch_npu's
allocator is not a ``DeviceAllocator``, so that call raises
``Allocator for npu is not a DeviceAllocator`` as soon as an NPU is among the
devices, and the conversion never starts. This module keeps the exact same
job graph (per-shard validation, per-shard ``convert_file``, config and index
finalization) but assigns shards to devices statically: shard ``i`` goes to
device ``i % len(devices)`` with at most ``max_workers_per_device`` shards in
flight per device.
"""

import os
import shutil
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import tqdm
from compressed_tensors.entrypoints.convert.convert_checkpoint import exec_jobs
from compressed_tensors.entrypoints.convert.convert_file import (
    convert_file,
    validate_file,
    write_checkpoint_quantization_config,
)
from compressed_tensors.entrypoints.convert.converters import (
    Converter,
    build_inverse_weight_maps,
)
from compressed_tensors.utils.safetensors_load import (
    get_checkpoint_files,
    get_weight_map,
    is_weights_file,
    update_safetensors_index,
)
from loguru import logger

__all__ = ["convert_checkpoint_static", "is_static_schedule_device"]


def is_static_schedule_device(device: object) -> bool:
    """Whether ``device`` names an accelerator compressed_tensors cannot schedule."""
    return str(device).split(":")[0] in ("npu", "mlu", "xpu")


def convert_checkpoint_static(
    model_stub: str | os.PathLike,
    save_directory: str | os.PathLike,
    converters: list[Converter],
    devices: list[str],
    max_workers_per_device: int = 1,
) -> None:
    """
    Convert every safetensors shard of ``model_stub`` into ``save_directory``.

    Mirrors ``convert_checkpoint`` but distributes shards over ``devices``
    round-robin instead of by free-memory sampling.

    :param model_stub: local checkpoint directory or Hub stub
    :param save_directory: output directory of the converted checkpoint
    :param converters: converters applied in order to every shard
    :param devices: torch devices (e.g. ``["npu:0", "npu:1"]``) shards are
      distributed over; each shard is processed on exactly one of them
    :param max_workers_per_device: shards converted concurrently per device
    """
    if not devices:
        raise ValueError("devices must not be empty")
    if max_workers_per_device < 1:
        raise ValueError(
            f"max_workers_per_device must be at least 1, got {max_workers_per_device}"
        )

    converters = converters if isinstance(converters, list) else [converters]
    model_files = get_checkpoint_files(model_stub)
    weight_map = get_weight_map(model_files)
    inverse_weight_maps = build_inverse_weight_maps(
        weight_map=weight_map,
        model_files=model_files,
        converters=converters,
    )
    Path(save_directory).mkdir(parents=True, exist_ok=True)

    validate_jobs: list[tuple[Callable, ...]] = []
    convert_jobs: list[tuple[Callable, ...]] = []
    for shard_name, resolved_path in model_files.items():
        save_path = Path(save_directory) / shard_name
        save_path.parent.mkdir(parents=True, exist_ok=True)
        if shard_name.endswith("safetensors"):
            if shard_name not in inverse_weight_maps:
                raise ValueError(
                    f"Could not find inverse_weight_map for shard {shard_name}"
                )
            inverse_weight_map = inverse_weight_maps[shard_name]
            validate_jobs.append((validate_file, inverse_weight_map, converters))
            convert_jobs.append(
                (convert_file, inverse_weight_map, save_path, converters)
            )
        else:
            if is_weights_file(shard_name):
                logger.warning(f"Skip processing for weights file {shard_name}")
            if str(resolved_path) != str(save_path):
                shutil.copyfile(resolved_path, save_path)

    # Validation runs on meta tensors, so it is cheap and device independent.
    exec_jobs(validate_jobs, max(1, min(len(validate_jobs), 32)), desc="Validating")

    def _run(job: tuple[Callable, ...], device: str):
        return job[0](*job[1:], device=device)

    total_size = 0
    merged_weight_map: Mapping[str, str] = {}
    workers = len(devices) * max_workers_per_device
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [
            executor.submit(_run, job, devices[index % len(devices)])
            for index, job in enumerate(convert_jobs)
        ]
        for future in tqdm.tqdm(
            as_completed(futures), total=len(futures), desc="Converting"
        ):
            shard_size, shard_weight_map = future.result()
            total_size += shard_size
            merged_weight_map.update(shard_weight_map)

    write_checkpoint_quantization_config(save_directory, converters)
    update_safetensors_index(save_directory, total_size, dict(merged_weight_map))
