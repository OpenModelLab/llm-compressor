# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# This file is a part of the vllm-ascend project.
"""DeepSeek-V4.1-Flash W4A8C8(int8): QuaRot + FlexAWQ-SSZ + FlexSmoothQuant.

Produces a compressed-tensors checkpoint for vLLM-Ascend on A2/A3 from the
official MXFP release, following the msModelSlim
``DeepSeek-V4.1-Flash-1017-w4a8`` recipe:

* offline QuaRot of the residual stream (hyper-connection mixing included);
* ``up-down`` smoothing of every routed expert, searched with the deployed
  INT4/INT8 quantizers (FlexAWQ-SSZ);
* ``norm-linear`` smoothing of ``attn_norm`` and ``attn.q_norm``;
* routed experts INT4 (SSZ) with dynamic INT8 activations, ``attn.wq_b``,
  ``attn.indexer.wq_b`` and the shared experts INT8 with dynamic INT8
  activations; everything else stays in BF16.

The forward model is the reference implementation in the checkpoint's
``inference/`` folder (``transformers`` has no ``deepseek_v41`` model). One
decoder layer is resident at a time, so the run needs a single device plus host
memory for the calibration activations, not a BF16 copy of the model.

Calibration samples are text-only ``messages`` records rendered with the
checkpoint's chat template, for example the science/code profiles of the
GLM-5.3-Flash calibration set (``text_quick_192.jsonl``). Image content is not
supported yet.

The output also carries ``optional/quarot.safetensors`` (the global rotation
the serving runtime needs for the Engram gate), unrotated draft copies of the
embedding and head, and ``calibration_report.json``.

Example::

    ASCEND_RT_VISIBLE_DEVICES=0 python \\
      examples/quantization_w4a8_int8/deepseek_v4_1_flash_w4a8c8_quarot_flex_ssz.py \\
      --model /mnt/models/DeepSeek-V4.1-Flash-1017 \\
      --calibration-data /mnt/data/calib/text_quick_192.jsonl \\
      --save-dir /mnt/models/DeepSeek-V4.1-Flash-1017-w4a8c8-llmc --device npu:0
"""

import argparse
import json
from pathlib import Path

import torch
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
        help="output directory; must not already hold a checkpoint",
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
        "--expert-format",
        choices=("int-quantized", "pack-quantized"),
        default="int-quantized",
    )
    parser.add_argument(
        "--expert-step",
        type=int,
        default=50,
        help="SSZ iterations of the final INT4 weights",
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
        help="rows per norm used by the search",
    )
    parser.add_argument("--shard-bytes", type=int, default=4 * 1024**3)
    parser.add_argument(
        "--engram-mode",
        choices=("copy", "skip"),
        default="copy",
        help="copy the Engram tables into the output",
    )
    parser.add_argument(
        "--no-rotate", action="store_true", help="ablation: skip QuaRot"
    )
    parser.add_argument(
        "--no-smooth-experts", action="store_true", help="ablation: skip FlexAWQ-SSZ"
    )
    parser.add_argument(
        "--no-smooth-norms", action="store_true", help="ablation: skip FlexSmoothQuant"
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="passed to the tokenizer loader",
    )
    args = parser.parse_args()
    if Path(args.save_dir).exists() and any(Path(args.save_dir).iterdir()):
        raise SystemExit(f"--save-dir must be empty or absent, got {args.save_dir}")
    if args.no_rotate and not (args.no_smooth_experts and args.no_smooth_norms):
        # The smoothing searches were tuned for a rotated stream.
        raise SystemExit(
            "--no-rotate requires --no-smooth-experts and --no-smooth-norms"
        )
    return args


def main() -> None:
    args = parse_args()
    if args.device.startswith("npu"):
        import torch_npu  # noqa: F401 -- registers the npu backend

    tokenizer = AutoTokenizer.from_pretrained(
        args.model, trust_remote_code=args.trust_remote_code
    )
    reference = reference_model.build_reference_model(
        checkpoint_dir=args.model, tokenizer=tokenizer, max_seq_len=args.max_seq_length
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
        rotate=not args.no_rotate,
        smooth_experts=not args.no_smooth_experts,
        smooth_norms=not args.no_smooth_norms,
        expert_format=args.expert_format,
        expert_step=args.expert_step,
        search_step=args.search_step,
        search_tokens=args.search_tokens,
        engram_mode=args.engram_mode,
    )
    report = pipeline.run_pipeline(
        reference, calibration_ids, args.save_dir, options, tokenizer=tokenizer
    )

    smoothed = [layer for layer in report["layers"] if layer["experts_smoothed"]]
    print(
        json.dumps(
            {
                "save_dir": args.save_dir,
                "layers": len(smoothed),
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
    torch.npu.empty_cache() if args.device.startswith("npu") else None


if __name__ == "__main__":
    main()
