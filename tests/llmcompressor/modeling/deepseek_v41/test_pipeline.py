# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# This file is a part of the vllm-ascend project.
"""End-to-end run of the streaming pipeline on a tiny on-disk checkpoint.

The checkpoint is written from the random tiny reference model in the layout
of the official release: attention and FFN linear weights are FP8 with E8M0
block scales, everything else is BF16. That exercises the same decode path the
real checkpoint takes.
"""

import dataclasses
import json
import shutil
from pathlib import Path

import pytest
import torch
from compressed_tensors.compressors.pack_quantized.helpers import unpack_from_int32
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

from llmcompressor.modeling.deepseek_v41 import (
    coverage,
    export,
    pipeline,
    r13,
    reference_model,
    transforms,
)

from .conftest import OFFICIAL_INFERENCE_DIR, requires_official

LINEAR_PREFIXES = (".attn.", ".ffn.", ".engram.")


def _write_tiny_checkpoint(directory: Path, reference) -> Path:
    """Write a checkpoint with small Engram projections beside the table."""
    checkpoint = directory / "checkpoint"
    (checkpoint / "inference").mkdir(parents=True)
    for name in ("model.py", "engram.py", "vision.py"):
        shutil.copy(
            Path(OFFICIAL_INFERENCE_DIR) / name, checkpoint / "inference" / name
        )
    config = dataclasses.asdict(reference.args)
    (checkpoint / "inference" / "config.json").write_text(json.dumps(config))
    (checkpoint / "config.json").write_text(
        json.dumps({"model_type": "deepseek_v41", "architectures": ["X"]})
    )

    tensors = {}
    tables = {}
    for name, parameter in reference.model.named_parameters():
        if ".engram.embed." in name:
            if name.endswith(".weight"):
                values = torch.linspace(-2, 2, parameter.numel()).reshape(
                    parameter.shape
                )
                tables[name] = values.to(torch.float8_e4m3fn)
            else:
                tables[name] = torch.full(parameter.shape, 128, dtype=torch.uint8).view(
                    torch.float8_e8m0fnu
                )
            continue
        value = parameter.detach().to(torch.bfloat16)
        is_linear = (
            name.endswith(".weight")
            and value.ndim == 2
            and any(prefix in name for prefix in LINEAR_PREFIXES)
        )
        if is_linear and value.shape[0] % 32 == 0 and value.shape[1] % 32 == 0:
            # E4M3 codes with an E8M0 block scale of exactly one (biased exponent 127).
            tensors[name] = value.to(torch.float8_e4m3fn)
            scales = torch.full(
                ((value.shape[0] + 31) // 32, (value.shape[1] + 31) // 32),
                127,
                dtype=torch.uint8,
            )
            tensors[name[: -len(".weight")] + ".scale"] = scales.view(
                torch.float8_e8m0fnu
            )
        else:
            tensors[name] = value
    for name in tuple(tensors):
        if ".engram." in name:
            tables[name] = tensors.pop(name)
    save_file(tensors, str(checkpoint / "model.safetensors"), metadata={"format": "pt"})
    weight_map = {name: "model.safetensors" for name in tensors}
    if tables:
        save_file(tables, checkpoint / "engram.safetensors", metadata={"format": "pt"})
        weight_map.update(dict.fromkeys(tables, "engram.safetensors"))
    (checkpoint / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )
    return checkpoint


def _calibration_ids(vocab_size):
    generator = torch.Generator().manual_seed(5)
    return [
        torch.randint(0, vocab_size, (length,), generator=generator)
        for length in (24, 40)
    ]


def _load(save_dir: Path):
    index = json.loads((save_dir / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    tensors = {}
    for shard in sorted(set(index.values())):
        with safe_open(save_dir / shard, framework="pt", device="cpu") as file:
            for name in file.keys():
                tensors[name] = file.get_tensor(name)
    return tensors


@pytest.fixture(scope="module")
def tiny_run(tmp_path_factory, official_module):
    from .conftest import make_reference

    directory = tmp_path_factory.mktemp("dsv41_pipeline")
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(
            WordLevel({str(i): i for i in range(256)}, unk_token="0")
        ),
        unk_token="0",
        chat_template="{{ messages[0]['content'] }}",
    )
    source = make_reference(
        official_module,
        tokenizer=tokenizer,
        vocab_size=len(tokenizer),
        dim=256,
        moe_inter_dim=256,
        engram_layer_ids=(2,),
        engram_num_embeddings=(256,),
        engram_max_ngram_size=2,
        engram_vocab_size=19,
        engram_n_heads=2,
        engram_head_dim=32,
        engram_compressed_vocab_size=len(tokenizer),
        swiglu_limit=0.1,
    )
    checkpoint = _write_tiny_checkpoint(directory, source)
    reference = reference_model.build_reference_model(
        checkpoint, tokenizer=tokenizer, max_seq_len=64
    )
    calibration_ids = _calibration_ids(reference.args.vocab_size)
    save_dir = directory / "out"
    forward_block = pipeline._forward_block
    stream = transforms.make_stream_rotation(reference.args.dim)
    with safe_open(checkpoint / "model.safetensors", framework="pt") as shard:
        rotated_embed = transforms.rotate_embedding(
            shard.get_tensor("embed.weight"), stream
        )

    def check_first_block(reference, block, hidden, pre_mix, key, hashes, inverse):
        if block.layer_id == 0:
            torch.testing.assert_close(
                hidden[0, :, 0], rotated_embed[calibration_ids[key]]
            )
            assert hashes[key].shape[:2] == (1, calibration_ids[key].numel())
        return forward_block(reference, block, hidden, pre_mix, key, hashes, inverse)

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(pipeline, "_forward_block", check_first_block)
        monkeypatch.setattr(export, "_COPY_BUFFER_BYTES", 1024)
        report = pipeline.run_pipeline(
            reference, calibration_ids, save_dir, pipeline.PipelineOptions(), tokenizer
        )
    return reference, save_dir, report


@requires_official
def test_reference_model_hydrates_from_the_checkpoint(
    tmp_path_factory, official_module
):
    from .conftest import make_reference

    directory = tmp_path_factory.mktemp("dsv41_hydrate")
    source = make_reference(official_module)
    checkpoint = _write_tiny_checkpoint(directory, source)
    reference = reference_model.build_reference_model(checkpoint)

    reference_model.hydrate_module(reference, reference.model.layers[0])

    # The calibration model is BF16, like the reference recipe.
    assert reference.model.layers[0].attn.wq_a.weight.dtype == torch.bfloat16
    assert reference.model.layers[1].attn.wq_a.weight.device.type == "meta"
    torch.testing.assert_close(
        reference.model.layers[0].attn.wq_a.weight,
        source.model.layers[0]
        .attn.wq_a.weight.to(torch.bfloat16)
        .to(torch.float8_e4m3fn)
        .to(torch.bfloat16),
        rtol=0,
        atol=0,
    )
    reference_model.offload_module(reference.model.layers[0])
    assert reference.model.layers[0].attn.wq_a.weight.device.type == "meta"
    software = dataclasses.replace(reference, software_mxfp=True)
    name = "layers.0.attn.wq_a.weight"
    weight = reference_model.decode_checkpoint_tensor(software, name, "meta")
    assert weight.is_meta and weight.dtype == torch.bfloat16


@requires_official
def test_pipeline_writes_quantized_and_float_tensors_in_the_checkpoint_namespace(
    tiny_run,
):
    reference, save_dir, _ = tiny_run
    tensors = _load(save_dir)
    args = reference.args
    expert = "layers.1.ffn.experts.0.w1"

    # Eight two's-complement INT4 codes per int32, packed along the input dim.
    packed = tensors[f"{expert}.weight_packed"]
    assert packed.dtype == torch.int32
    assert packed.shape == (args.moe_inter_dim, args.dim * 4 // 32)
    assert tensors[f"{expert}.weight_shape"].tolist() == [args.moe_inter_dim, args.dim]
    assert f"{expert}.weight" not in tensors
    codes = unpack_from_int32(packed, 4, tensors[f"{expert}.weight_shape"])
    assert codes.dtype == torch.int8 and codes.min() >= -8 and codes.max() <= 7
    assert tensors[f"{expert}.weight_scale"].shape == (args.moe_inter_dim, 1)
    assert tensors["layers.1.ffn.experts.0.w2.weight_packed"].shape == (
        args.dim,
        args.moe_inter_dim * 4 // 32,
    )

    query = "layers.1.attn.wq_b"
    assert tensors[f"{query}.weight"].dtype == torch.int8
    assert tensors[f"{query}.weight_scale"].shape == (args.n_heads * args.head_dim, 1)

    # Everything else stays float, in the dtype of the reference recipe.
    assert tensors["layers.1.attn.wq_a.weight"].dtype == torch.bfloat16
    assert tensors["layers.1.ffn.gate.weight"].dtype == torch.bfloat16
    assert tensors["layers.1.hc_attn_fn"].dtype == torch.float32
    assert tensors["layers.1.attn.attn_sink"].dtype == torch.float32
    assert "layers.1.attn_norm.weight" in tensors
    assert {name for name in tensors if name.endswith(".scale")} == {
        "layers.2.engram.embed.scale"
    }
    assert tensors["layers.2.engram.wkv.weight"].dtype == torch.bfloat16
    table_keys = {f"layers.2.engram.embed.{suffix}" for suffix in ("weight", "scale")}
    index = json.loads((save_dir / "model.safetensors.index.json").read_text())
    table_shard = index["weight_map"]["layers.2.engram.embed.weight"]
    with (
        safe_open(
            reference.checkpoint / "engram.safetensors", framework="pt"
        ) as source,
        safe_open(save_dir / table_shard, framework="pt") as output,
    ):
        assert set(source.keys()) > table_keys
        assert set(output.keys()) == table_keys
        for key in table_keys:
            torch.testing.assert_close(
                output.get_tensor(key).view(torch.uint8),
                source.get_tensor(key).view(torch.uint8),
                atol=0,
                rtol=0,
            )
    assert index["metadata"]["total_size"] == sum(t.nbytes for t in tensors.values())
    indices = torch.tensor([[[0, 255], [127, 0]]])
    table = reference.model.layers[2].engram.embed
    weights = tensors["layers.2.engram.embed.weight"].float()
    torch.testing.assert_close(table(indices), (2 * weights[indices]).bfloat16())


@requires_official
def test_pipeline_exports_rotation_and_draft_copies(tiny_run):
    reference, save_dir, _ = tiny_run
    args = reference.args
    tensors = _load(save_dir)
    config = json.loads((save_dir / "config.json").read_text())

    with safe_open(
        save_dir / "optional" / "quarot.safetensors", framework="pt"
    ) as file:
        rotation = file.get_tensor("global_rotation")
    assert rotation.shape == (args.dim, args.dim) and rotation.dtype == torch.float32
    torch.testing.assert_close(
        rotation @ rotation.T, torch.eye(args.dim), atol=1e-5, rtol=1e-5
    )
    assert config["engram_rotation_config"]["value_basis"] == "quarot_global"

    # The draft reads unrotated copies; the backbone embedding is rotated.
    assert tensors["mtp.0.embed.weight"].shape == tensors["embed.weight"].shape
    assert (
        tensors[f"mtp.{args.n_mtp_layers - 1}.head.weight"].shape
        == tensors["head.weight"].shape
    )
    assert not torch.equal(tensors["mtp.0.embed.weight"], tensors["embed.weight"])
    torch.testing.assert_close(
        tensors["norm.weight"], torch.ones_like(tensors["norm.weight"])
    )

    quantization = config["quantization_config"]
    assert quantization["quant_method"] == "compressed-tensors"
    # The experts store packed INT4, the INT8 projections one code per byte.
    assert quantization["format"] == "mixed-precision"
    assert quantization["config_groups"]["routed_experts"]["weights"]["num_bits"] == 4
    assert quantization["config_groups"]["routed_experts"]["format"] == "pack-quantized"
    assert quantization["config_groups"]["w8a8"]["weights"]["num_bits"] == 8
    assert quantization["config_groups"]["w8a8"]["format"] == "int-quantized"
    assert set(quantization["config_groups"]) == {"routed_experts", "w8a8"}
    assert quantization["optional"]["quarot"]["rotation_map"]["global_rotation"] == (
        "optional/quarot.safetensors"
    )
    assert config["model_type"] == "deepseek_v41"
    tokenizer = PreTrainedTokenizerFast.from_pretrained(save_dir)
    assert (
        tokenizer.apply_chat_template(
            [{"role": "user", "content": "17"}], tokenize=False
        )
        == "17"
    )


@requires_official
def test_pipeline_reports_the_smoothing_results(tiny_run):
    _, save_dir, report = tiny_run
    saved = json.loads((save_dir / "calibration_report.json").read_text())

    assert saved == report
    assert len(report["layers"]) == 5
    for layer in report["layers"]:
        smoothed = [alpha for alpha in layer["expert_alpha"] if alpha is not None]
        # Experts without a calibration token are reported as null and skipped.
        assert 0 < len(smoothed) == layer["experts_smoothed"] <= 8
        assert len(layer["expert_alpha"]) == 8
        assert all(0.0 <= alpha <= 1.0 for alpha in smoothed)
        # Every expert reports how many calibration rows reached it; a null
        # alpha is exactly an expert that no row reached.
        assert len(layer["expert_tokens"]) == 8
        assert all(
            (alpha is None) == (rows == 0)
            for alpha, rows in zip(layer["expert_alpha"], layer["expert_tokens"])
        )
        assert sum(layer["expert_tokens"]) > 0
        assert 0.0 <= layer["attn_norm"]["alpha"] <= 1.0
        assert 0.0 <= layer["query_norm"]["beta"] <= 1.0


@requires_official
def test_pipeline_software_mxfp_matches_native_cpu(tiny_run, tmp_path):
    native, native_dir, native_report = tiny_run
    tokenizer = PreTrainedTokenizerFast.from_pretrained(native_dir)
    software = reference_model.build_reference_model(
        native.checkpoint, tokenizer=tokenizer, max_seq_len=64, software_mxfp=True
    )
    report = pipeline.run_pipeline(
        software,
        _calibration_ids(native.args.vocab_size),
        tmp_path,
        pipeline.PipelineOptions(),
        tokenizer,
    )
    assert report["options"]["software_mxfp"]
    assert report["layers"] == native_report["layers"]
    expected = _load(native_dir)
    actual = _load(tmp_path)
    assert actual.keys() == expected.keys()
    for name in expected:
        torch.testing.assert_close(
            actual[name].view(torch.uint8),
            expected[name].view(torch.uint8),
            atol=0,
            rtol=0,
            msg=name,
        )


@requires_official
def test_r13_partial_export(tiny_run, tmp_path, monkeypatch):
    native, native_dir, _ = tiny_run
    tokenizer = PreTrainedTokenizerFast.from_pretrained(native_dir)

    def run(name, selected):
        reference = reference_model.build_reference_model(
            native.checkpoint, tokenizer=tokenizer, max_seq_len=64, software_mxfp=True
        )
        directory = tmp_path / name
        pipeline.run_pipeline(
            reference,
            _calibration_ids(native.args.vocab_size),
            directory,
            pipeline.PipelineOptions(expert_int8_layers=selected, expert_search="full"),
            tokenizer,
        )
        return directory

    base = run("r12", (1, 4))
    full = run("full", (1, 3, 4))
    output = tmp_path / "r13"
    prefix = "layers.3.ffn.experts."
    # Force a scale across a shard boundary and keep an untouched main shard.
    index = json.loads((base / r13.INDEX).read_text())
    mapping = index["weight_map"]
    scale = prefix + "0.w2.weight_scale"
    shard = mapping[scale]
    with safe_open(base / shard, framework="pt") as f:
        tensors = {k: f.get_tensor(k).clone() for k in f.keys()}
    for key, name in (
        (scale, "split.safetensors"),
        ("layers.1.attn_norm.weight", "other.safetensors"),
    ):
        save_file({key: tensors.pop(key)}, base / name)
        mapping[key] = name
    save_file(tensors, base / shard, metadata={"format": "pt"})
    (base / r13.INDEX).write_text(json.dumps(index))
    before = {
        p.relative_to(base): p.read_bytes() for p in base.rglob("*") if p.is_file()
    }
    r13.build(native.checkpoint, base, output, layer=3, previous=(1, 4))
    assert all((base / name).read_bytes() == data for name, data in before.items())
    for name in ("other.safetensors", "model-engram-00001.safetensors"):
        assert (base / name).samefile(output / name)
    for name in (shard, r13.INDEX, r13.REPORT, "config.json"):
        assert not (base / name).samefile(output / name)
    assert not (output / "split.safetensors").exists()
    assert json.loads((output / "config.json").read_text()) == json.loads(
        (full / "config.json").read_text()
    )
    old, actual, expected = _load(base), _load(output), _load(full)
    assert actual.keys() == expected.keys()
    for key, value in actual.items():
        reference = expected[key] if key.startswith(prefix) else old[key]
        assert torch.equal(value.view(torch.uint8), reference.view(torch.uint8)), key
    report = json.loads((output / r13.REPORT).read_text())
    assert report["options"]["expert_int8_layers"] == [1, 3, 4]
    assert report["layers"][3]["experts_smoothed"] == 0
    assert json.loads((output / r13.INDEX).read_text())["metadata"][
        "total_size"
    ] == sum(t.nbytes for t in actual.values())
    with pytest.raises(FileExistsError):
        r13.build(native.checkpoint, base, output, layer=3, previous=(1, 4))
    with pytest.raises(ValueError, match="Unexpected r12 INT8"):
        r13.build(native.checkpoint, base, tmp_path / "invalid")

    def fail_link(*args):
        raise OSError("hard links unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(r13.os, "link", fail_link)
        with pytest.raises(OSError, match="hard links unavailable"):
            r13.build(
                native.checkpoint, base, tmp_path / "failed", layer=3, previous=(1, 4)
            )
    assert not (tmp_path / "failed").exists()
    assert not list(tmp_path.glob(".r13-*"))
    assert all((base / name).read_bytes() == data for name, data in before.items())


def test_expert_int8_targets_are_disjoint():
    scope = export.QuantScope(expert_int8_layers=(15, 39))
    groups = scope.quantization_config()["config_groups"]
    for layer in range(40):
        for proj in ("w1", "w2", "w3"):
            name = f"layers.{layer}.ffn.experts.0.{proj}"
            assert [
                group["weights"]["num_bits"]
                for group in groups.values()
                for target in group["targets"]
                if export.match_name(name, target)
            ] == [8 if layer in (15, 39) else 4]


@requires_official
@pytest.mark.parametrize("layers", [(-1,), (5,), (1, 1)])
def test_invalid_expert_int8_layers(tiny_run, tmp_path, layers):
    native, _, _ = tiny_run
    options = pipeline.PipelineOptions(expert_int8_layers=layers)
    with pytest.raises(ValueError, match="expert_int8_layers"):
        pipeline.run_pipeline(
            native, _calibration_ids(native.args.vocab_size), tmp_path / "out", options
        )
    assert not (tmp_path / "out").exists()


@requires_official
@pytest.mark.parametrize(
    "expert_search, int8_layers", [("w2", ()), ("full", ()), ("full", (1, 4))]
)
def test_pipeline_parallel_loading_and_expert_workers_match_sequential(
    tiny_run, tmp_path, expert_search, int8_layers
):
    """Reading ahead, threaded decoding and worker processes change where the work runs.

    The result must not change.
    """
    native, native_dir, native_report = tiny_run
    tokenizer = PreTrainedTokenizerFast.from_pretrained(native_dir)
    ids = _calibration_ids(native.args.vocab_size)

    def run(name, options):
        reference = reference_model.build_reference_model(
            native.checkpoint, tokenizer=tokenizer, max_seq_len=64, software_mxfp=True
        )
        save_dir = tmp_path / name
        report = pipeline.run_pipeline(reference, ids, save_dir, options, tokenizer)
        return report, save_dir

    # One reading thread, nothing read ahead: the original sequential loading.
    options = pipeline.PipelineOptions(
        expert_search=expert_search, expert_int8_layers=int8_layers
    )
    sequential_report, sequential_dir = run(
        "sequential", dataclasses.replace(options, load_workers=1, prefetch=False)
    )
    # ``tiny_run`` already read every layer ahead with the default thread count.
    report, workers_dir = run(
        "workers", dataclasses.replace(options, expert_devices=("cpu", "cpu"))
    )

    assert report["layers"] == sequential_report["layers"]
    assert report["options"]["expert_search"] == expert_search
    if expert_search == "w2":
        assert report["layers"] == native_report["layers"]
    else:
        for layer in report["layers"]:
            assert len(layer["expert_rerank"]) == len(layer["expert_alpha"])
            for alpha, info in zip(layer["expert_alpha"], layer["expert_rerank"]):
                if alpha is None:
                    assert info is None
                    continue
                losses = {c["alpha"]: c["loss"] for c in info["candidates"]}
                assert 0 in losses and info["coarse_alpha"] in losses
                assert losses[alpha] == min(losses.values())
    assert report["options"]["expert_devices"] == ["cpu", "cpu"]
    expected = _load(sequential_dir)
    assert report["options"]["expert_int8_layers"] == list(int8_layers)
    for layer in report["layers"]:
        layer_id = layer["layer"]
        if layer_id in int8_layers:
            assert layer["experts_smoothed"] == 0
            assert sum(layer["expert_tokens"]) > 0
            assert all(alpha is None for alpha in layer["expert_alpha"])
        for expert in range(len(layer["expert_tokens"])):
            for proj in ("w1", "w2", "w3"):
                name = f"layers.{layer_id}.ffn.experts.{expert}.{proj}"
                assert f"{name}.weight_scale" in expected
                if layer_id in int8_layers:
                    assert expected[f"{name}.weight"].dtype == torch.int8
                    assert f"{name}.weight_packed" not in expected
                    assert f"{name}.weight_shape" not in expected
                else:
                    assert expected[f"{name}.weight_packed"].dtype == torch.int32
                    assert f"{name}.weight" not in expected
    index = (sequential_dir / "model.safetensors.index.json").read_text()
    compare_dirs = [workers_dir]
    if expert_search == "w2":
        compare_dirs.append(native_dir)
    for directory in compare_dirs:
        actual = _load(directory)
        assert actual.keys() == expected.keys()
        assert json.loads(index) == json.loads(
            (directory / "model.safetensors.index.json").read_text()
        )
        for name in expected:
            torch.testing.assert_close(
                actual[name].view(torch.uint8),
                expected[name].view(torch.uint8),
                atol=0,
                rtol=0,
                msg=name,
            )


@requires_official
def test_pipeline_leaves_experts_below_the_token_threshold_unsmoothed(
    tiny_run, tmp_path
):
    """An expert with fewer calibration rows than the threshold keeps its weights."""
    native, native_dir, native_report = tiny_run
    tokenizer = PreTrainedTokenizerFast.from_pretrained(native_dir)
    reference = reference_model.build_reference_model(
        native.checkpoint, tokenizer=tokenizer, max_seq_len=64, software_mxfp=True
    )
    threshold = 2
    report = pipeline.run_pipeline(
        reference,
        _calibration_ids(native.args.vocab_size),
        tmp_path,
        pipeline.PipelineOptions(min_expert_tokens=threshold),
        tokenizer,
    )
    for expected, actual in zip(native_report["layers"], report["layers"]):
        assert actual["expert_tokens"] == expected["expert_tokens"]
        for rows, alpha_before, alpha_after in zip(
            expected["expert_tokens"], expected["expert_alpha"], actual["expert_alpha"]
        ):
            if rows < threshold:
                assert alpha_after is None
            else:
                # The same rows give the same alpha as without the threshold.
                assert alpha_after == alpha_before
        assert actual["experts_smoothed"] == sum(
            alpha is not None for alpha in actual["expert_alpha"]
        )
    assert report["options"]["min_expert_tokens"] == threshold


@requires_official
def test_coverage_counts_match_the_pipeline_report(tiny_run):
    """The screen counts the first block exactly and keeps every block's fan-out."""
    native, native_dir, native_report = tiny_run
    tokenizer = PreTrainedTokenizerFast.from_pretrained(native_dir)
    reference = reference_model.build_reference_model(
        native.checkpoint, tokenizer=tokenizer, max_seq_len=64
    )
    ids = _calibration_ids(native.args.vocab_size)
    layers = coverage.count_expert_tokens(reference, ids, pipeline.PipelineOptions())
    totals = [coverage.token_totals(table) for table in layers]
    # The first block sees the same input states, so its counts are identical.
    assert totals[0] == native_report["layers"][0]["expert_tokens"]
    for table, recorded in zip(layers, native_report["layers"]):
        # Later blocks start from unsmoothed states, so individual experts can
        # differ; every token still fans out to the same number of experts.
        assert sum(map(sum, table)) == sum(recorded["expert_tokens"])
        assert len(table) == len(ids)
        assert all(len(sample) == len(recorded["expert_tokens"]) for sample in table)


@requires_official
def test_pipeline_refuses_to_overwrite_completed_checkpoint(tiny_run):
    reference, save_dir, _ = tiny_run
    with pytest.raises(FileExistsError):
        pipeline.run_pipeline(
            reference, [torch.arange(8)], save_dir, pipeline.PipelineOptions()
        )
