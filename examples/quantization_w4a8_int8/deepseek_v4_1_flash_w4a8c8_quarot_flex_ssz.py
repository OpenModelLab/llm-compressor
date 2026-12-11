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
  activations. Routed INT4 codes are stored one per byte.

The forward model is the reference implementation in the checkpoint's
``inference/`` folder (``transformers`` has no ``deepseek_v41`` model). One
decoder layer is resident at a time, so the run needs a single device plus host
memory for the calibration activations, not a BF16 copy of the model.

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
      --device npu:0 --software-mxfp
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
            args.search_tokens,
        )
    ):
        parser.error("sample, sequence length and search budgets must be positive")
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


if __name__ == "__main__":
    main()
