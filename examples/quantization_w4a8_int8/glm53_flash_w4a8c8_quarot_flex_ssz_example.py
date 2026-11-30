"""GLM53 backbone: offline QuaRot -> FlexSmooth -> MinMax/SSZ/MinMax.

Reuses native llm-compressor oneshot, Hadamard, FlexSmooth search, SSZ and CT
export. GLM53 topology glue lives beside this example, not in framework src/.
The calibration graph includes single-step MTP and native image embeddings.
Image messages are an explicit data extension to the raw-token reference.
"""

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
import random
import re
import sys
from pathlib import Path
from time import perf_counter


def read_raw_calibration(path, limit=None):
    """reference-compatible raw strings, original file order, no chat template."""
    text = path.read_text(encoding="utf-8")
    records = (
        json.loads(text)
        if path.suffix.lower() == ".json"
        else [json.loads(line) for line in text.splitlines() if line.strip()]
    )
    if isinstance(records, list):
        records = [
            record.get("inputs_pretokenized", record)
            if isinstance(record, dict)
            else record
            for record in records
        ]
    if (
        not isinstance(records, list)
        or not records
        or any(not isinstance(record, str) or not record.strip() for record in records)
    ):
        raise ValueError("Raw calibration must contain nonempty JSON strings")
    return records if limit is None else records[:limit]


def raw_dataloader(records, tokenizer, max_seq_length):
    from torch.utils.data import DataLoader, Dataset

    class RawDataset(Dataset):
        def __len__(self):
            return len(records)

        def __getitem__(self, index):
            encoded = dict(tokenizer(records[index], return_tensors="pt", padding=True))
            if encoded["input_ids"].shape[-1] > max_seq_length:
                raise ValueError(
                    f"Raw calibration record {index + 1} exceeds length limit"
                )
            return encoded

    return DataLoader(RawDataset(), batch_size=None, num_workers=0)


def preprocess(
    model, processor, loader, *, loss_chunk_tokens=4096, reference_graph=False
):
    """Separate lifecycles guarantee collection uses the rotated model."""
    from contextlib import nullcontext

    from glm53_flash_calibration import calibration_graph
    from glm53_flash_preprocessing import (
        Glm53FlexSmoothModifier,
        Glm53QuaRotModifier,
        build_glm53_plans,
    )

    from llmcompressor import oneshot

    build_glm53_plans(model)  # complete geometry check before the first mutation
    rotation = Glm53QuaRotModifier(strict_recipe=True)
    started = perf_counter()
    oneshot(
        model=model,
        processor=processor,
        recipe=rotation,
        pipeline="datafree",
        tie_word_embeddings=False,
    )
    timings = {"quarot_seconds": perf_counter() - started}
    matrices = {
        name: matrix.to_dense().cpu() for name, matrix in rotation.matrices.items()
    }
    smoothing = Glm53FlexSmoothModifier(
        loss_chunk_tokens=loss_chunk_tokens, strict_recipe=True
    )
    started = perf_counter()
    with calibration_graph(model) if reference_graph else nullcontext():
        oneshot(
            model=model,
            processor=processor,
            recipe=smoothing,
            dataset=loader,
            pipeline="sequential",
            sequential_targets=[
                "Glm5NextTextDecoderLayer",
                "Glm53MTPDecoder",
                "Glm5NextVisionBlock",
                "Glm5NextVisionPatchMerger",
            ],
            sequential_targets_per_subgraph=1,
            sequential_offload_device="cpu",
            # Preserve the outputs captured before the smoothing writeback.
            propagate_error=False,
            moe_calibrate_all_experts=not reference_graph,
            tie_word_embeddings=False,
        )
    timings["flex_smooth_seconds"] = perf_counter() - started
    return matrices, smoothing.diagnostics, timings


def _json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def quantized_modules(model, groups):
    import torch

    patterns = [re.compile(t[3:]) for g in groups.values() for t in g["targets"]]
    modules = {
        name: module
        for name, module in model.named_modules()
        if any(p.fullmatch(name) for p in patterns)
    }
    if not modules or not any(".experts." in name for name in modules):
        raise ValueError("No linearized GLM backbone experts matched the recipe")
    if any(not isinstance(module, torch.nn.Linear) for module in modules.values()):
        raise ValueError("Quantized targets must be per-expert 2D Linear modules")
    return modules


def load_records(path, num_samples, seed, allow_text_only=False):
    records = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        record = json.loads(line)
        messages = record.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError(f"Line {line_number}: expected non-empty messages")
        has_image = False
        for message in messages:
            content = message.get("content")
            if isinstance(content, str):
                continue
            if not isinstance(content, list) or not content:
                raise ValueError(f"Line {line_number}: invalid message content")
            for block in content:
                if block.get("type") == "image":
                    has_image = True
                    image = block.get("image")
                    if not isinstance(image, str) or not image:
                        raise ValueError(f"Line {line_number}: image path is required")
                    if "://" not in image and not image.startswith("data:"):
                        image_path = Path(image)
                        if not image_path.is_absolute():
                            image_path = path.parent / image_path
                        if not image_path.is_file():
                            raise ValueError(f"Missing calibration image: {image_path}")
                        block["image"] = str(image_path.resolve())
                elif block.get("type") != "text":
                    raise ValueError(
                        "Use HF text/image content blocks for this example"
                    )
        records.append((messages, has_image, line_number))
    if not records:
        raise ValueError("Calibration JSONL is empty")
    random.Random(seed).shuffle(records)
    records = records[:num_samples]
    modalities = {item[1] for item in records}
    if len(modalities) != 1:
        raise ValueError(
            "Use an all-image or all-text calibration file: mixed forward branches "
            "are not safe with a single sequential trace"
        )
    if modalities == {False} and not allow_text_only:
        raise ValueError(
            "MMMU calibration needs images; use --allow-text-only for probes"
        )
    return records


def make_dataloader(records, processor, max_seq_length):
    import torch
    from torch.utils.data import DataLoader, Dataset

    class CalibrationDataset(Dataset):
        def __len__(self):
            return len(records)

        def __getitem__(self, index):
            messages, _, line = records[index]
            encoded = dict(
                processor.apply_chat_template(
                    messages,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                    add_generation_prompt=False,
                    truncation=False,
                )
            )
            if encoded["input_ids"].shape[-1] > max_seq_length:
                raise ValueError(
                    f"Line {line} exceeds --max-seq-length; shorten the sample or "
                    "adjust image resolution. Do not slice image token sequences."
                )
            if not all(isinstance(value, torch.Tensor) for value in encoded.values()):
                raise ValueError("Processor must return tensor-only model inputs")
            if records[index][1] and not (
                "pixel_values" in encoded and "image_grid_thw" in encoded
            ):
                raise ValueError("Image sample lost pixel_values/image_grid_thw")
            return encoded

    # Each processor result already includes the text batch dimension and packed
    # image/grid structure. Do not stack or squeeze these tensors again.
    return DataLoader(CalibrationDataset(), batch_size=None, num_workers=0)


def make_ssz_groups(num_layers, step):
    from glm53_flash_quantization import make_config_groups

    groups = make_config_groups(num_layers)
    groups["routed"]["weights"].update(observer="ssz", observer_kwargs={"step": step})
    return groups


def expected_mlp_projections(config, *, include_mtp=False):
    """Derive the complete backbone scope independently of regex matching."""
    text = config.get("text_config", config)
    if not isinstance(text, dict):
        raise ValueError("Expected a GLM text config")
    layers = text.get("num_hidden_layers")
    types = text.get("mlp_layer_types")
    if (
        not isinstance(layers, int)
        or isinstance(layers, bool)
        or layers < 1
        or not isinstance(types, (list, tuple))
        or len(types) != layers
        or any(kind not in ("dense", "sparse") for kind in types)
    ):
        raise ValueError("Expected one dense/sparse mlp_layer_types entry per layer")
    experts, shared = text.get("n_routed_experts"), text.get("n_shared_experts")
    if include_mtp:
        from types import SimpleNamespace

        from glm53_flash_calibration import mtp_count

        types = [*types, *(["sparse"] * mtp_count(SimpleNamespace(**text)))]
    if "sparse" in types and any(
        not isinstance(value, int) or isinstance(value, bool) or value < 1
        for value in (experts, shared)
    ):
        raise ValueError("Sparse GLM layers require positive routed/shared counts")
    expected = {}
    for index, kind in enumerate(types):
        prefix = f"model.language_model.layers.{index}.mlp"
        stems = (
            [(prefix, "dense")]
            if kind == "dense"
            else [
                *[(f"{prefix}.experts.{i}", "routed") for i in range(experts)],
                (f"{prefix}.shared_experts", "shared"),
            ]
        )
        for stem, family in stems:
            for projection in ("gate", "up", "down"):
                expected[f"{stem}.{projection}_proj"] = family
    return expected


def build_modifiers(groups, step):
    from llmcompressor.modifiers.quantization import QuantizationModifier, SSZModifier

    return {
        family: SSZModifier(config_groups={family: groups[family]}, step=step)
        if family == "routed"
        else QuantizationModifier(config_groups={family: groups[family]})
        for family in ("dense", "routed", "shared")
    }


def prepare_generation_config(config):
    # Preserve GLM sampling fields while making strict save validation succeed.
    if (
        config.top_p is not None or config.temperature is not None
    ) and not config.do_sample:
        config.do_sample = True
    config.validate(strict=True)


def environment_report():
    versions = {}
    for package in (
        "llmcompressor",
        "compressed-tensors",
        "transformers",
        "torch",
        "torch-npu",
        "torchvision",
    ):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return dict(
        python=sys.version,
        packages=versions,
        imported_modules={
            name: str(importlib.import_module(name).__file__)
            for name in ("llmcompressor", "compressed_tensors", "transformers", "torch")
        },
    )


def validate_export(output, scope, *, repair=False, include_mtp=False):
    from glm53_flash_ct_config import audit_config

    audit = audit_config(output, repair=repair, include_mtp=include_mtp)
    if (
        any(
            audit["projections"].get(name, 0) != count
            for name, count in scope["projection_counts"].items()
        )
        or audit.get("projection_names_sha256") != scope["projection_names_sha256"]
    ):
        raise ValueError("Exported MLP scope differs from the validated source scope")
    return audit


def quantize_mlp(model, processor, step=50, *, strict_recipe=False, include_mtp=False):
    """Apply the YAML's three weight quantizers through native data-free oneshot."""
    from compressed_tensors.offload import OffloadCache

    from llmcompressor import oneshot

    if step < 1:
        raise ValueError("step must be positive")
    if any(getattr(m, "quantization_scheme", None) for m in model.modules()):
        raise ValueError("Start from an unquantized floating model")
    config = model.config.get_text_config()
    count = config.num_hidden_layers
    if include_mtp:
        from glm53_flash_calibration import mtp_count

        count += mtp_count(config)
    groups = make_ssz_groups(count, step)
    if strict_recipe:
        from glm53_flash_quantization import strict_groups

        groups = strict_groups(count, step)
    expected = expected_mlp_projections(model.config.to_dict(), include_mtp=include_mtp)
    modules = quantized_modules(model, groups)
    missing, extra = (
        sorted(expected.keys() - modules.keys()),
        sorted(modules.keys() - expected.keys()),
    )
    if missing or extra:
        raise ValueError(
            f"Incomplete MLP scope: missing={missing[:5]}, extra={extra[:5]}"
        )
    with OffloadCache.disable_onloading():
        for name, module in modules.items():
            if module.weight.ndim != 2 or not module.weight.is_floating_point():
                raise ValueError(f"Expected floating 2D source projection: {name}")
    counts = {name: 0 for name in groups}
    for name in modules:
        family = (
            "routed"
            if ".experts." in name
            else "shared"
            if ".shared_experts." in name
            else "dense"
        )
        counts[family] += 1
    timings = {}
    if strict_recipe:
        from llmcompressor.modifiers.quantization import QuantizationModifier

        modifiers = {
            family: QuantizationModifier(config_groups={family: groups[family]})
            for family in groups
        }
    else:
        modifiers = build_modifiers(groups, step)
    model.eval()
    for family in ("dense", "routed", "shared"):
        if not counts[family]:
            timings[family] = 0.0
            continue
        started = perf_counter()
        print(f"Starting {family}: {counts[family]} projections", flush=True)
        oneshot(
            model=model,
            processor=processor,
            recipe=modifiers[family],
            pipeline="datafree",
            tie_word_embeddings=False,
        )
        timings[family] = perf_counter() - started
        print(f"Finished {family}: {timings[family]:.1f}s", flush=True)
    return dict(
        projection_counts=counts,
        quantization_seconds=timings,
        projection_names_sha256=hashlib.sha256(
            "\n".join(sorted(expected)).encode()
        ).hexdigest(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--save-dir", type=Path)
    parser.add_argument("--offload-dir", type=Path)
    parser.add_argument("--calibration-file", type=Path)
    parser.add_argument(
        "--calibration-format",
        choices=("raw", "messages"),
        default="raw",
        help="raw strings, or image-bearing messages through AutoProcessor",
    )
    parser.add_argument("--num-calibration-samples", type=int)
    parser.add_argument("--max-seq-length", type=int, default=4096)
    parser.add_argument("--step", type=int, default=50)
    parser.add_argument(
        "--flex-loss-chunk-tokens",
        type=int,
        help="Deprecated: the strict recipe uses full-tensor search",
    )
    parser.add_argument("--device", choices=("cpu", "npu:0"), default="npu:0")
    parser.add_argument("--linearize-after-load", action="store_true")
    parser.add_argument("--disable-mtp", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument(
        "--calibration-check-only",
        action="store_true",
        help="Validate processor inputs and lengths, without loading model weights",
    )
    args = parser.parse_args()
    if args.flex_loss_chunk_tokens is not None:
        parser.error(
            "Strict recipe requires full-tensor search; omit --flex-loss-chunk-tokens"
        )
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        parser.error("This example is single-process")
    if (
        args.step < 1
        or args.max_seq_length < 1
        or (
            args.num_calibration_samples is not None
            and args.num_calibration_samples < 1
        )
    ):
        parser.error("step, length and sample limit must be positive")
    source = args.model.resolve()
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    text_config = config.get("text_config", config)
    for owner in (config, text_config):
        if any(
            owner.get(key) is not None
            for key in (
                "quantization_config",
                "quarot_config",
                "flex_smooth_config",
            )
        ):
            parser.error("Start from original, unquantized and untransformed BF16")
    mtp = text_config.get("num_nextn_predict_layers", 0) or 0
    if mtp not in (0, 1):
        parser.error("Only a single next-token predictor is supported")
    if mtp and args.disable_mtp:
        parser.error("The complete recipe includes MTP; omit --disable-mtp")
    from glm53_flash_quantization import strict_groups

    expected_mlp_projections(config, include_mtp=True)
    if args.plan_only:
        print(
            json.dumps(
                dict(
                    stages=[
                        "offline_quarot",
                        "flex_smooth_quant:norm-linear:auto-alpha-beta",
                        "dense:minmax:W8A8",
                        "routed:ssz:W4A8",
                        "shared:minmax:W8A8",
                    ],
                    rotation_seed=1234,
                    rotation_precision="float32",
                    block_size=None,
                    online=False,
                    down_proj_online_layers=[],
                    config_groups=strict_groups(
                        text_config["num_hidden_layers"] + mtp, args.step
                    ),
                    calibration_protocol=(
                        "image messages -> processor chat template"
                        if args.calibration_format == "messages"
                        else "raw strings -> tokenizer; no chat template"
                    ),
                    full_reference_recipe=False,
                    alignment_scope="backbone and single-step MTP",
                    numeric_contract=(
                        "reference data-free weight kernels; "
                        "full-tensor Flex; dense rotations"
                    ),
                    mtp="single-step" if mtp else "absent",
                ),
                indent=2,
            )
        )
        return
    if not args.save_dir or not args.calibration_file:
        parser.error("--save-dir and --calibration-file are required")
    if args.calibration_format == "messages":
        records = load_records(
            args.calibration_file, args.num_calibration_samples or 2**63 - 1, 42
        )
    else:
        records = read_raw_calibration(
            args.calibration_file, args.num_calibration_samples
        )
    if (
        args.num_calibration_samples is not None
        and len(records) != args.num_calibration_samples
    ):
        parser.error(
            "Calibration file has fewer records than --num-calibration-samples"
        )
    output = args.save_dir.resolve()
    offload = (args.offload_dir or output.with_name(output.name + "-offload")).resolve()
    folders = (source, output, offload)
    for index, left in enumerate(folders):
        for right in folders[index + 1 :]:
            if left.is_relative_to(right) or right.is_relative_to(left):
                parser.error("Keep source/output/offload directories separate")
    for folder in (output, offload):
        if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
            parser.error(f"Use a fresh empty output/offload directory: {folder}")

    import torch
    from safetensors.torch import save_file
    from transformers import AutoProcessor, GenerationConfig, set_seed

    if args.device.startswith("npu"):
        import torch_npu  # noqa: F401

        torch.npu.set_device(args.device)
    elif torch.accelerator.is_available():
        parser.error(
            "CPU mode requires accelerators hidden; avoid implicit device selection"
        )
    from glm53_flash_calibration import load_recipe_model

    if (source / "generation_config.json").exists():
        prepare_generation_config(GenerationConfig.from_pretrained(source))
    set_seed(42)
    processor = AutoProcessor.from_pretrained(source)
    tokenizer = getattr(processor, "tokenizer", processor)
    if args.calibration_format == "messages":
        loader = make_dataloader(records, processor, args.max_seq_length)
    else:
        loader = raw_dataloader(records, tokenizer, args.max_seq_length)
    # Validate all input lengths/tokenization before modifying model weights.
    token_hash = hashlib.sha256()
    inputs_hash = hashlib.sha256()
    token_count = 0
    lengths = []
    for batch in loader:
        token_count += batch["input_ids"].numel()
        lengths.append(batch["input_ids"].shape[-1])
        for key in ("input_ids", "attention_mask"):
            token_hash.update(key.encode())
            token_hash.update(batch[key].contiguous().numpy().tobytes())
        for key, tensor in sorted(batch.items()):
            inputs_hash.update(f"{key}:{tensor.dtype}:{tuple(tensor.shape)}".encode())
            inputs_hash.update(tensor.contiguous().view(torch.uint8).numpy().tobytes())
    calibration = dict(
        file=str(args.calibration_file.resolve()),
        sha256=hashlib.sha256(args.calibration_file.read_bytes()).hexdigest(),
        samples=len(records),
        format=args.calibration_format,
        image_samples=sum(record[1] for record in records)
        if args.calibration_format == "messages"
        else 0,
        selected_lines=[record[2] for record in records]
        if args.calibration_format == "messages"
        else None,
        total_input_tokens=token_count,
        min_input_tokens=min(lengths),
        max_input_tokens=max(lengths),
        max_seq_length=args.max_seq_length,
        input_ids_and_mask_sha256=token_hash.hexdigest(),
        all_model_inputs_sha256=inputs_hash.hexdigest(),
        protocol="image messages; processor chat template; seed-42 shuffle"
        if args.calibration_format == "messages"
        else "raw strings; tokenizer; original order; no template",
        raw_texts_sha256=hashlib.sha256(
            json.dumps(records, ensure_ascii=False).encode()
        ).hexdigest()
        if args.calibration_format == "raw"
        else None,
    )
    if args.calibration_check_only:
        print(
            json.dumps(
                dict(calibration_check="passed", calibration=calibration), indent=2
            )
        )
        return
    offload.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    model = load_recipe_model(
        source,
        torch.bfloat16,
        linearize_after_load=args.linearize_after_load,
        offload_folder=str(offload),
        device_map={"": "cpu"} if args.device == "cpu" else "auto_offload",
    )
    load_seconds = perf_counter() - started
    prepare_generation_config(model.generation_config)
    model.eval()
    model.config.get_text_config().use_cache = False
    matrices, diagnostics, timings = preprocess(
        model, processor, loader, reference_graph=True
    )
    result = quantize_mlp(
        model, processor, args.step, strict_recipe=True, include_mtp=True
    )
    started = perf_counter()
    model.save_pretrained(output, save_compressed=True, max_shard_size="4GB")
    exported_config = json.loads((output / "config.json").read_text(encoding="utf-8"))
    exported_config["architectures"] = ["Glm5NextForConditionalGeneration"]
    if mtp:
        exported_config["quantization_config"]["is_rot_used"] = True
    (output / "config.json").write_text(
        json.dumps(exported_config, indent=2) + "\n", encoding="utf-8"
    )
    audit = validate_export(output, result, repair=True, include_mtp=True)
    processor.save_pretrained(output)
    # These are reproducibility assets, not additional checkpoint model keys.
    # Backbone transforms are fully folded into ordinary weights and norm gains.
    save_file(matrices, output / "glm53_rotation.safetensors")
    scales = {name: details["scale"] for name, details in diagnostics.items()}
    save_file(scales, output / "glm53_flex_scales.safetensors")
    report = dict(
        completion_status="complete",
        full_reference_recipe=False,
        reference_algorithm_contract=args.calibration_format == "raw",
        export_and_serving_differences=[
            "compressed-tensors",
            "runtime dynamic INT8 cache",
        ],
        algorithm_chain_complete=True,
        alignment_scope="GLM53 backbone and single-step MTP",
        calibration_graph=(
            "fixed-index FP32 sparse attention; simplified KDA; "
            "routed-only MoE; single-step MTP"
        )
        if args.calibration_format == "raw"
        else (
            "native image encoder and placeholder insertion; fixed-index sparse "
            "attention; simplified KDA; routed-only MoE; single-step MTP"
        ),
        algorithm="offline QuaRot -> FlexSmooth -> MinMax/SSZ/MinMax",
        numeric_contract=dict(
            weight_qparams="strict symmetric endpoints and storage-dtype fitting",
            minmax_int8_denominator=127,
            ssz="source dtype and convergence, not FP32 replacement",
            flex_search="full-tensor native source-equivalent proxy",
            calibration_propagation="captured outputs before smoothing writeback",
            rotation="seeded Hadamard; dense FP32 application",
            mlp_calibration="unclipped FP32 SiLU/product/down; output in input dtype",
        ),
        calibration_precision_equivalence_verified=False,
        calibration_precision_boundary=(
            "Explicit FP32 down-weight promotion is an example-local compatibility "
            "choice. The reference Python caller passes FP32 activation to a BF16 "
            "Linear without autocast; CPU rejects this mixed dtype. NPU execution "
            "equivalence has not been established."
        ),
        mtp="single-step" if mtp else "absent",
        source_mtp_layers=mtp,
        runtime_cache="dynamic-int8",
        rotation=dict(seed=1234, precision="float32", online=False, block_size=None),
        flex_smooth=dict(
            subgraphs=["norm-linear"],
            max_tokens=None,
            loss_chunk_tokens=args.flex_loss_chunk_tokens,
            propagate_error=False,
            results={
                name: {k: v for k, v in detail.items() if k != "scale"}
                for name, detail in diagnostics.items()
            },
        ),
        calibration=calibration,
        source_model=str(source),
        source_files_sha256={
            name: hashlib.sha256((source / name).read_bytes()).hexdigest()
            for name in (
                "config.json",
                "generation_config.json",
                "model.safetensors.index.json",
            )
            if (source / name).exists()
        },
        source_weight_shards_content_hashed=False,
        environment=environment_report(),
        load_path="linearize-after-load"
        if args.linearize_after_load
        else "load-context",
        load_seconds=load_seconds,
        save_and_audit_seconds=perf_counter() - started,
        export_audit=audit,
        **timings,
        **result,
        script_sha256={
            name: hashlib.sha256(
                Path(__file__).with_name(name).read_bytes()
            ).hexdigest()
            for name in (
                Path(__file__).name,
                "glm53_flash_preprocessing.py",
                "glm53_flash_calibration.py",
                "glm53_flash_quantization.py",
                "glm53_flash_ct_config.py",
            )
        },
    )
    pending = output / "calibration_report.json.tmp"
    pending.write_text(
        json.dumps(_json_safe(report), indent=2, allow_nan=False), encoding="utf-8"
    )
    pending.replace(output / "calibration_report.json")


if __name__ == "__main__":
    main()
