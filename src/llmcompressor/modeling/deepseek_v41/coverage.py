# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# This file is a part of the vllm-ascend project.
"""Count the calibration rows that reach each routed expert of every block.

The count is what the up/down smoothing search sees for an expert: rows of
``w2``'s input recorded during the block's calibration forward. Screening
runs only those forward passes, without the smoothing search, quantization or
export, so a candidate calibration set can be checked for expert coverage
before a full quantization run.

The counts of the first block equal the pipeline's ``expert_tokens`` exactly.
Later blocks are approximate: their input states differ slightly from the
pipeline's, which forwards the weights after smoothing. The tiny numerical
change can flip a few routing decisions.
"""

from concurrent.futures import ThreadPoolExecutor

import torch

from llmcompressor.modeling.deepseek_v41 import pipeline, reference_model, transforms
from llmcompressor.modeling.deepseek_v41.pipeline import PipelineOptions
from llmcompressor.modeling.deepseek_v41.reference_model import ReferenceModel


@torch.no_grad()
def count_expert_tokens(
    reference: ReferenceModel,
    calibration_ids: list[torch.Tensor],
    options: PipelineOptions,
) -> list[list[list[int]]]:
    """Rows reaching each routed expert, per block and per calibration sample.

    Returns one ``[samples][experts]`` integer table per block, in the order of
    ``reference.model.layers`` and of the block's experts. The first block's
    table sums to the ``expert_tokens`` of its report line exactly; later
    blocks are approximate, since screening forwards the unsmoothed weights
    between blocks (see the module docstring).
    """
    if not calibration_ids or any(ids.numel() == 0 for ids in calibration_ids):
        raise ValueError("screening requires non-empty token sequences")
    args = reference.args
    device = torch.device(options.device)
    stream = transforms.make_stream_rotation(args.dim)
    query = transforms.make_query_rotation(args.q_lora_rank)
    inverse_stream = transforms.inverse(stream)
    reference.shared.device = options.device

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
    engram_hashes = pipeline._engram_hashes(reference, calibration_ids)

    counts: list[list[list[int]]] = []
    layers = reference.model.layers
    staged = None
    with ThreadPoolExecutor(1, thread_name_prefix="dsv41-prefetch") as prefetch:
        for index, block in enumerate(layers):
            layer = f"layer {block.layer_id + 1}/{args.n_layers}"
            with pipeline._time_stage(f"{layer} hydrate", device):
                reference_model.hydrate_module(
                    reference,
                    block,
                    device,
                    staged=staged,
                    workers=options.load_workers,
                )
            staged = None
            upcoming = layers[index + 1] if index + 1 < len(layers) else None
            prefetched = pipeline._start_prefetch(
                reference, upcoming, options, prefetch
            )
            with pipeline._time_stage(f"{layer} rotate", device):
                transforms.rotate_block(block, stream, query)

            experts = [expert for expert in block.ffn.experts if expert is not None]
            table = [[0] * len(experts) for _ in calibration_ids]
            current = {"sample": 0}

            def count_rows(expert_index):
                def hook(_module, hook_args):
                    if hook_args:
                        value = hook_args[0]
                        table[current["sample"]][expert_index] += (
                            value.numel() // value.shape[-1]
                        )

                return hook

            handles = [
                expert.w2.register_forward_pre_hook(count_rows(expert_index))
                for expert_index, expert in enumerate(experts)
            ]
            try:
                with pipeline._time_stage(f"{layer} forward", device):
                    next_states = []
                    for sample, (hidden, pre_mix) in enumerate(states):
                        current["sample"] = sample
                        result = pipeline._forward_block(
                            reference,
                            block,
                            hidden.to(options.device),
                            pre_mix.to(options.device),
                            sample,
                            engram_hashes,
                            inverse_stream,
                        )
                        next_states.append(tuple(tensor.to("cpu") for tensor in result))
            finally:
                for handle in handles:
                    handle.remove()
                if device.type == "npu":
                    torch.npu.synchronize(device)
                reference_model.offload_module(block)
            counts.append(table)
            states = next_states
            staged = pipeline._finish_prefetch(prefetched, layer)
    return counts


def token_totals(table: list[list[int]]) -> list[int]:
    """Per-expert row counts summed over the samples of one block."""
    return [sum(sample[expert] for sample in table) for expert in range(len(table[0]))]
