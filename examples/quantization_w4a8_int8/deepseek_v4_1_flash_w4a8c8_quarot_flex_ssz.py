# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# This file is a part of the vllm-ascend project.
"""DeepSeek-V4.1-Flash W4A8C8(int8): QuaRot + FlexAWQ-SSZ + FlexSmoothQuant.

Produces a compressed-tensors checkpoint for vLLM-Ascend on A2/A3 from the
official MXFP release, following the msModelSlim
``DeepSeek-V4.1-Flash-1017-w4a8`` recipe:

* offline QuaRot of the residual stream (hyper-connection mixing included);
* ``up-down`` smoothing of experts reached by calibration tokens, searched with
  the deployed clamp and INT4/INT8 quantizers (FlexAWQ-SSZ);
* ``norm-linear`` smoothing of ``attn_norm`` and ``attn.q_norm``;
* routed experts INT4 (SSZ) with dynamic INT8 activations, ``attn.wq_b``,
  ``attn.indexer.wq_b`` and the shared experts INT8 with dynamic INT8
  activations. Routed INT4 codes are packed eight to an int32
  (compressed-tensors ``pack-quantized``). With ``--expert-int8-layers 15,39``,
  all routed w1/w2/w3 in those zero-based layers skip INT4 smoothing and use
  per-channel INT8 MinMax with dynamic INT8 activations. Omit the option to
  keep all routed experts in INT4.

The forward model is the reference implementation in the checkpoint's
``inference/`` folder (``transformers`` has no ``deepseek_v41`` model). One
decoder layer is resident at a time, so the run needs a single device plus host
memory for the calibration activations, not a BF16 copy of the model.

The weights of each layer are read and host-decoded by ``--load-workers``
threads, one layer ahead of its use. The per-expert searches and INT4
quantization take most of the remaining time; ``--expert-devices`` hands them
to worker processes on other cards, e.g. with
``ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 --device npu:0
--expert-devices npu:1,npu:2,npu:3,npu:4,npu:5,npu:6,npu:7``. Device indices
count the cards made visible by ``ASCEND_RT_VISIBLE_DEVICES``.

Calibration samples are text-only ``messages`` records rendered with the
checkpoint's chat template, for example the science/code profiles of the
GLM-5.3-Flash calibration set (``text_quick_192.jsonl``). Image content is not
supported yet.

The output includes tokenizer files, byte-preserved Engram table tensors,
``optional/quarot.safetensors``, unrotated draft copies of the embedding and head,
and ``calibration_report.json``.

Example::

    ASCEND_RT_VISIBLE_DEVICES=0 python \\
      examples/quantization_w4a8_int8/deepseek_v4_1_flash_w4a8c8_quarot_flex_ssz.py \\
      --model /mnt/models/DeepSeek-V4.1-Flash-1017 \\
      --calibration-data /mnt/data/calib/text_quick_192.jsonl \\
      --save-dir /mnt/models/DeepSeek-V4.1-Flash-1017-w4a8c8-llmc \\
      --device npu:0 --software-mxfp \\
      --expert-devices npu:1,npu:2,npu:3,npu:4,npu:5,npu:6,npu:7
"""

import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer

from llmcompressor.modeling.deepseek_v41 import pipeline, reference_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--model",
        required=True,
        help="official DeepSeek-V4.1-Flash-1017 checkpoint directory",
    )
    parser.add_argument(
        "--save-dir",
        required=True,
        help="output directory, empty or absent",
    )
    parser.add_argument(
        "--calibration-data",
        required=True,
        help="JSONL with text-only ``messages`` records",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=None,
        help="use the first N samples (default: all)",
    )
    parser.add_argument(
        "--max-seq-length",
        type=int,
        default=2048,
        help="prompt token budget per sample",
    )
    parser.add_argument(
        "--device",
        default="npu:0",
        help="device that holds one decoder layer at a time",
    )
    parser.add_argument(
        "--software-mxfp",
        action="store_true",
        help="decode MXFP weights on CPU and emulate E4M3 in the forward (use on A2)",
    )
    parser.add_argument(
        "--expert-devices",
        default="",
        help=(
            "comma-separated devices, e.g. npu:1,npu:2, whose worker processes run "
            "the per-expert searches and INT4 quantization (default: on --device); "
            "list every other visible card"
        ),
    )
    parser.add_argument(
        "--load-workers",
        type=int,
        default=8,
        help="threads that read and host-decode the weights of a layer",
    )
    parser.add_argument(
        "--no-prefetch",
        action="store_true",
        help="read each layer's weights when it is hydrated instead of one layer ahead",
    )
    parser.add_argument(
        "--expert-int8-layers",
        help="comma-separated zero-based layers whose routed experts use W8A8 "
        "instead of W4A8 (e.g. 15,39; default: none)",
    )
    parser.add_argument(
        "--expert-search",
        choices=("w2", "full"),
        default="w2",
        help="full reranks the best three w2 candidates and alpha=0 on the full expert",
    )
    parser.add_argument(
        "--min-expert-tokens",
        type=int,
        default=1,
        help=(
            "smallest number of calibration rows an expert must receive to be "
            "smoothed; an expert below it keeps its weights (default: 1)"
        ),
    )
    parser.add_argument(
        "--expert-step",
        type=int,
        default=50,
        help="SSZ iterations for full-expert reranking and final INT4 weights",
    )
    parser.add_argument(
        "--search-step",
        type=int,
        default=10,
        help="SSZ iterations inside the up-down search",
    )
    parser.add_argument(
        "--search-tokens",
        type=int,
        default=8192,
        help="rows per norm used by the search and its statistics; 0 uses all rows",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="passed to the tokenizer loader",
    )
    args = parser.parse_args()
    if any(
        value is not None and value <= 0
        for value in (
            args.num_samples,
            args.max_seq_length,
            args.expert_step,
            args.search_step,
            args.load_workers,
            args.min_expert_tokens,
        )
    ):
        parser.error(
            "sample, sequence length, search and loading budgets must be positive"
        )
    if args.search_tokens < 0:
        parser.error("--search-tokens must not be negative")
    expert_devices = tuple(
        device.strip() for device in args.expert_devices.split(",") if device.strip()
    )
    if args.device in expert_devices:
        parser.error(
            f"--expert-devices must not include --device ({args.device}): the workers "
            "would share the card that runs the forward passes"
        )
    if len(set(expert_devices)) != len(expert_devices):
        parser.error("--expert-devices must not repeat a device")
    args.expert_devices = expert_devices
    try:
        args.expert_int8_layers = (
            tuple(map(int, args.expert_int8_layers.split(",")))
            if args.expert_int8_layers is not None
            else ()
        )
    except ValueError:
        parser.error("--expert-int8-layers requires comma-separated integer IDs")
    if Path(args.save_dir).exists() and any(Path(args.save_dir).iterdir()):
        raise SystemExit(f"--save-dir must be empty or absent, got {args.save_dir}")
    return args


def main() -> None:
    args = parse_args()
    if args.device.startswith("npu"):
        import torch_npu  # noqa: F401 -- registers the npu backend

    tokenizer = AutoTokenizer.from_pretrained(
        args.model, trust_remote_code=args.trust_remote_code
    )
    reference = reference_model.build_reference_model(
        checkpoint_dir=args.model,
        tokenizer=tokenizer,
        max_seq_len=args.max_seq_length,
        software_mxfp=args.software_mxfp,
    )
    calibration_ids = reference_model.load_calibration_ids(
        tokenizer,
        args.calibration_data,
        num_samples=args.num_samples,
        max_seq_len=args.max_seq_length,
    )
    tokens = sum(ids.numel() for ids in calibration_ids)
    print(f"calibration: {len(calibration_ids)} samples, {tokens} tokens")

    options = pipeline.PipelineOptions(
        device=args.device,
        expert_step=args.expert_step,
        search_step=args.search_step,
        search_tokens=args.search_tokens,
        load_workers=args.load_workers,
        prefetch=not args.no_prefetch,
        expert_devices=args.expert_devices,
        min_expert_tokens=args.min_expert_tokens,
        expert_search=args.expert_search,
        expert_int8_layers=args.expert_int8_layers,
    )
    report = pipeline.run_pipeline(
        reference, calibration_ids, args.save_dir, options, tokenizer=tokenizer
    )

    print(
        json.dumps(
            {
                "save_dir": args.save_dir,
                "layers": len(report["layers"]),
                "expert_int8_layers": args.expert_int8_layers,
                "experts_smoothed": sum(
                    layer["experts_smoothed"] for layer in report["layers"]
                ),
                "mean_expert_alpha": (
                    sum(
                        sum(a for a in layer["expert_alpha"] if a is not None)
                        for layer in report["layers"]
                    )
                    / max(
                        1, sum(layer["experts_smoothed"] for layer in report["layers"])
                    )
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
