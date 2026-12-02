"""
Keep selected shards out of a checkpoint conversion and merge them back.

``model_free_ptq`` (and ``compressed_tensors.entrypoints.convert.convert_checkpoint``)
schedule one job per safetensors shard and load every tensor of a shard onto
the conversion device before any converter runs. Checkpoints that carry very
large tensors which must stay byte-identical (e.g. the DeepSeek-V4.1-Flash
Engram lookup tables, ~95 GiB each) therefore cannot be passed through
``ignore`` alone: the tensors would still be loaded and re-saved.

The helpers here build a *conversion view* of the checkpoint that omits the
shards holding bypassed tensors (symlinking everything else and rewriting the
safetensors index), and merge the omitted shards back into the converted
output once the conversion has finished.
"""

import json
import os
import re
import shutil
import struct
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Literal

from compressed_tensors.utils.safetensors_load import (
    SAFE_WEIGHTS_INDEX_NAME,
    find_safetensors_index_file,
    get_checkpoint_files,
)

__all__ = [
    "BypassPlan",
    "LinkMode",
    "build_conversion_view",
    "find_bypass_shards",
    "merge_bypassed_shards",
    "shard_tensor_sizes",
]

LinkMode = Literal["symlink", "hardlink", "copy"]

_SAFETENSORS_SUFFIX = ".safetensors"
_HEADER_LENGTH_BYTES = 8


@dataclass(frozen=True)
class BypassPlan:
    """
    Shards to skip during conversion and the tensors they hold.

    :param model_files: all files of the source checkpoint (relative path ->
      resolved path)
    :param index_name: relative path of the safetensors index file
    :param bypassed_shards: relative path -> resolved path of skipped shards
    :param bypassed_tensors: tensor name -> relative shard path for skipped
      tensors
    """

    model_files: Mapping[str, str]
    index_name: str
    bypassed_shards: Mapping[str, str]
    bypassed_tensors: Mapping[str, str] = field(default_factory=dict)


def shard_tensor_sizes(shard_path: str | os.PathLike) -> dict[str, int]:
    """
    Read a safetensors header and return the byte size of every tensor.

    :param shard_path: path to a ``.safetensors`` file
    :return: tensor name -> size in bytes
    """
    with open(shard_path, "rb") as file:
        header_length = struct.unpack("<Q", file.read(_HEADER_LENGTH_BYTES))[0]
        header = json.loads(file.read(header_length))
    return {
        name: info["data_offsets"][1] - info["data_offsets"][0]
        for name, info in header.items()
        if name != "__metadata__"
    }


def _matches_any(name: str, patterns: Iterable[str | re.Pattern]) -> bool:
    for pattern in patterns:
        if isinstance(pattern, re.Pattern):
            if pattern.search(name):
                return True
        elif re.search(pattern.removeprefix("re:"), name):
            return True
    return False


def find_bypass_shards(
    model_stub: str | os.PathLike,
    tensor_patterns: Iterable[str | re.Pattern],
) -> BypassPlan:
    """
    Locate the shards that exclusively hold tensors matching ``tensor_patterns``.

    A shard can only be bypassed as a whole, so every tensor it contains must
    match; a partially matching shard raises ``ValueError`` so the caller can
    re-pack the checkpoint instead of silently dropping tensors.

    :param model_stub: local checkpoint directory (or Hub stub)
    :param tensor_patterns: regexes (optionally prefixed with ``re:``) or
      compiled patterns matched against tensor names
    :return: :class:`BypassPlan` describing the shards to skip
    """
    patterns = tuple(tensor_patterns)
    if not patterns:
        raise ValueError("tensor_patterns must not be empty")

    model_files = get_checkpoint_files(model_stub)
    index_path = find_safetensors_index_file(model_files)
    if index_path is None:
        raise ValueError(
            f"No safetensors index found in {model_stub}; cannot bypass shards"
        )
    with open(index_path) as file:
        weight_map = json.load(file)["weight_map"]

    index_name = next(name for name, path in model_files.items() if path == index_path)
    tensors_by_shard: dict[str, list[str]] = {}
    for tensor, shard in weight_map.items():
        tensors_by_shard.setdefault(shard, []).append(tensor)

    bypassed_shards: dict[str, str] = {}
    bypassed_tensors: dict[str, str] = {}
    for shard, tensors in tensors_by_shard.items():
        if not any(_matches_any(tensor, patterns) for tensor in tensors):
            continue
        unmatched = [tensor for tensor in tensors if not _matches_any(tensor, patterns)]
        if unmatched:
            raise ValueError(
                f"Shard {shard} mixes bypassed tensors with {len(unmatched)} "
                f"tensors that must be converted, e.g. {unmatched[:3]}. "
                "Re-pack the checkpoint so bypassed tensors live in their own shards."
            )
        if shard not in model_files:
            raise FileNotFoundError(
                f"Index references shard {shard} which is not present in the checkpoint"
            )
        bypassed_shards[shard] = model_files[shard]
        for tensor in tensors:
            bypassed_tensors[tensor] = shard

    if not bypassed_shards:
        raise ValueError(
            f"No tensor in {model_stub} matches the bypass patterns {patterns}"
        )

    return BypassPlan(
        model_files=model_files,
        index_name=index_name,
        bypassed_shards=bypassed_shards,
        bypassed_tensors=bypassed_tensors,
    )


def _link_or_copy(
    source: str | os.PathLike, destination: str | os.PathLike, link_mode: LinkMode
):
    parent = os.path.dirname(destination)
    if parent:
        os.makedirs(parent, exist_ok=True)
    if os.path.lexists(destination):
        # Idempotent: a previous view build (or merge) already exposed this file.
        if os.path.realpath(destination) == os.path.realpath(source):
            return
        raise FileExistsError(
            f"{destination} already exists and does not point at {source}"
        )
    try:
        if link_mode == "symlink":
            os.symlink(os.path.abspath(source), destination)
        elif link_mode == "hardlink":
            os.link(source, destination)
        elif link_mode == "copy":
            shutil.copyfile(source, destination)
        else:
            raise ValueError(
                f"Unsupported link_mode {link_mode!r}, "
                "expected one of symlink/hardlink/copy"
            )
    except OSError as error:
        if link_mode == "hardlink":
            # Cross-device hard links are impossible; fall back to a copy.
            shutil.copyfile(source, destination)
        else:
            raise error


def build_conversion_view(
    plan: BypassPlan,
    view_dir: str | os.PathLike,
    link_mode: LinkMode = "symlink",
) -> str:
    """
    Materialize a checkpoint directory without the bypassed shards.

    Every non-bypassed file is linked into ``view_dir`` under its original
    relative path and the safetensors index is rewritten to describe only the
    kept tensors (``metadata.total_size`` is recomputed from shard headers).

    :param plan: plan returned by :func:`find_bypass_shards`
    :param view_dir: directory to create; must not already contain an index
    :param link_mode: how to expose the kept files
    :return: path of ``view_dir``, to be passed as ``model_stub``
    """
    os.makedirs(view_dir, exist_ok=True)

    with open(plan.model_files[plan.index_name]) as file:
        index = json.load(file)
    kept_weight_map = {
        tensor: shard
        for tensor, shard in index["weight_map"].items()
        if shard not in plan.bypassed_shards
    }

    total_size = 0
    for name, resolved in plan.model_files.items():
        if name == plan.index_name or name in plan.bypassed_shards:
            continue
        _link_or_copy(resolved, os.path.join(view_dir, name), link_mode)
        if name.endswith(_SAFETENSORS_SUFFIX):
            total_size += sum(shard_tensor_sizes(resolved).values())

    metadata = dict(index.get("metadata") or {})
    metadata["total_size"] = total_size
    index_path = os.path.join(view_dir, plan.index_name)
    with open(index_path, "w") as file:
        json.dump(
            {"metadata": metadata, "weight_map": kept_weight_map},
            file,
            indent=2,
            sort_keys=True,
        )
    return str(view_dir)


def merge_bypassed_shards(
    plan: BypassPlan,
    save_directory: str | os.PathLike,
    link_mode: LinkMode = "symlink",
) -> dict[str, int]:
    """
    Add the bypassed shards back to a converted checkpoint.

    The shards are linked into ``save_directory`` under their original names
    and the converted ``model.safetensors.index.json`` is extended with their
    tensors and byte sizes.

    :param plan: plan returned by :func:`find_bypass_shards`
    :param save_directory: output directory of the conversion
    :param link_mode: how to expose the bypassed shards
    :return: counts of merged shards and tensors, and the final index total size
    """
    index_path = os.path.join(save_directory, SAFE_WEIGHTS_INDEX_NAME)
    if not os.path.exists(index_path):
        raise FileNotFoundError(
            f"{index_path} not found; run the conversion before merging"
        )

    added_tensors = 0
    added_bytes = 0
    for shard, resolved in plan.bypassed_shards.items():
        _link_or_copy(resolved, os.path.join(save_directory, shard), link_mode)
        sizes = shard_tensor_sizes(resolved)
        added_tensors += len(sizes)
        added_bytes += sum(sizes.values())

    with open(index_path) as file:
        index = json.load(file)
    weight_map = index["weight_map"]
    overlapping = sorted(set(weight_map) & set(plan.bypassed_tensors))
    if overlapping:
        raise ValueError(
            f"Converted checkpoint already defines tensors {overlapping[:3]}"
        )
    weight_map.update(plan.bypassed_tensors)
    metadata = dict(index.get("metadata") or {})
    total_size = int(metadata.get("total_size", 0)) + added_bytes
    metadata["total_size"] = total_size
    with open(index_path, "w") as file:
        json.dump(
            {"metadata": metadata, "weight_map": weight_map},
            file,
            indent=2,
            sort_keys=True,
        )

    return {
        "shards": len(plan.bypassed_shards),
        "tensors": added_tensors,
        "bytes": added_bytes,
        "total_size": total_size,
    }
