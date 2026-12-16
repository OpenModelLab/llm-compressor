# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# This file is a part of the vllm-ascend project.
"""Screen candidate calibration samples for the routed-expert coverage of a checkpoint.

Runs only the calibration forward passes (no smoothing search, quantization or
export) and counts, for every block, calibration sample and routed expert, how
many rows reached the expert. The first block's counts equal the
``expert_tokens`` the quantization pipeline reports for the same samples;
later blocks are approximate because screening does not smooth the weights
between blocks, which can flip a few routing decisions.

With ``--existing-report`` (a ``calibration_report.json`` from an earlier
quantization) the script measures the experts that received fewer than
``--min-tokens`` rows there, and with ``--select N`` greedily picks up to N
candidate samples that cover the largest remaining deficit, so a calibration
set can be extended where coverage is thin without growing the token budget
everywhere.

Screening costs the forward passes of the candidates on one device: keep
``--num-samples`` and ``--max-seq-length`` modest when screening a large pool.

Example::

    python examples/quantization_w4a8_int8/deepseek_v4_1_flash_coverage_screen.py \\
      --model /mnt/models/DeepSeek-V4.1-Flash-1017 \\
      --calibration-data /mnt/data/calib/swe_384.jsonl \\
      --num-samples 128 --max-seq-length 2048 \\
      --device npu:0 --software-mxfp \\
      --existing-report /path/to/calibration_report.json \\
      --min-tokens 100 --select 32 \\
      --output /tmp/coverage_screen.json
"""

import argparse
import json
import statistics
from pathlib import Path

from transformers import AutoTokenizer

from llmcompressor.modeling.deepseek_v41 import coverage, reference_model
from llmcompressor.modeling.deepseek_v41.pipeline import PipelineOptions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", required=True, help="official checkpoint directory")
    parser.add_argument("--calibration-data", required=True, help="candidate JSONL")
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--max-seq-length", type=int, default=8192)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--software-mxfp", action="store_true")
    parser.add_argument("--load-workers", type=int, default=8)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument(
        "--output", required=True, help="where to write the JSON result"
    )
    parser.add_argument(
        "--existing-report",
        default=None,
        help="calibration_report.json whose low-token experts are the coverage target",
    )
    parser.add_argument(
        "--min-tokens",
        type=int,
        default=100,
        help="experts with fewer rows than this in the existing report are the target",
    )
    parser.add_argument(
        "--select",
        type=int,
        default=0,
        help="greedily pick this many candidate samples for the remaining deficit",
    )
    args = parser.parse_args()
    if (
        any(
            value is not None and value <= 0
            for value in (
                args.num_samples,
                args.max_seq_length,
                args.load_workers,
                args.min_tokens,
            )
        )
        or args.select < 0
    ):
        parser.error("budgets must be positive and --select non-negative")
    return args


def coverage_summary(totals: list[int], min_tokens: int) -> dict:
    return {
        "total_rows": sum(totals),
        "zero": sum(1 for rows in totals if rows == 0),
        "below_min": sum(1 for rows in totals if rows < min_tokens),
        "median": statistics.median(totals) if totals else 0,
        "max": max(totals) if totals else 0,
    }


def greedy_select(layers, existing_tokens, min_tokens: int, limit: int):
    """Pick samples that reduce the largest per-expert deficit below ``min_tokens``."""
    deficits = []
    for totals in existing_tokens:
        deficits.append([max(0, min_tokens - rows) for rows in totals])
    targets = sum(1 for layer in deficits for deficit in layer if deficit > 0)
    selected = []
    while len(selected) < limit:
        best, best_gain = None, 0
        for sample in range(len(layers[0])):
            gain = sum(
                min(deficits[layer][expert], layers[layer][sample][expert])
                for layer in range(len(layers))
                for expert in range(len(deficits[layer]))
                if deficits[layer][expert] > 0
            )
            if gain > best_gain:
                best, best_gain = sample, gain
        if best is None:
            break
        selected.append(best)
        for layer in range(len(layers)):
            for expert in range(len(deficits[layer])):
                deficits[layer][expert] = max(
                    0, deficits[layer][expert] - layers[layer][best][expert]
                )
    remaining = sum(1 for layer in deficits for deficit in layer if deficit > 0)
    return {"targets": targets, "selected": selected, "remaining": remaining}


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
    ids = reference_model.load_calibration_ids(
        tokenizer,
        args.calibration_data,
        num_samples=args.num_samples,
        max_seq_len=args.max_seq_length,
    )
    print("candidates: %d samples, %d tokens" % (len(ids), sum(x.numel() for x in ids)))
    options = PipelineOptions(
        device=args.device,
        load_workers=args.load_workers,
        min_expert_tokens=args.min_tokens,
    )
    layers = coverage.count_expert_tokens(reference, ids, options)
    totals_per_layer = [coverage.token_totals(layer) for layer in layers]
    result = {"options": vars(args), "layers": layers, "totals": totals_per_layer}
    for index, totals in enumerate(totals_per_layer):
        summary = coverage_summary(totals, args.min_tokens)
        print(
            "layer %02d rows=%d zero=%d below_%d=%d median=%s"
            % (
                index,
                summary["total_rows"],
                summary["zero"],
                args.min_tokens,
                summary["below_min"],
                summary["median"],
            )
        )
    if args.existing_report is not None:
        report = json.loads(Path(args.existing_report).read_text())
        existing = [layer["expert_tokens"] for layer in report["layers"]]
        if len(existing) != len(layers):
            raise SystemExit(
                "existing report has %d layers, screened %d"
                % (len(existing), len(layers))
            )
        before = sum(
            1 for rows in existing for value in rows if value < args.min_tokens
        )
        print("existing report: %d experts below %d rows" % (before, args.min_tokens))
        selection = greedy_select(layers, existing, args.min_tokens, args.select)
        result["selection"] = selection
        print(
            "selection: targets=%d selected=%d remaining=%d samples=%s"
            % (
                selection["targets"],
                len(selection["selected"]),
                selection["remaining"],
                selection["selected"],
            )
        )
    Path(args.output).write_text(json.dumps(result) + "\n")
    print("written:", args.output)


if __name__ == "__main__":
    main()
