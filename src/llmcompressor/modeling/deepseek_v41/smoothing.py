# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# This file is a part of the vllm-ascend project.
"""Activation-aware channel smoothing for the DeepSeek-V4.1-Flash W4A8 recipe.

Both smoothings rescale an intermediate channel ``j`` by ``s_j`` and undo it in
the consumer. The expert search accounts for the fixed SwiGLU clamp between
the two projections.

* ``up-down`` (``w3 -> w2`` of an expert): ``w3``'s output ``j`` is divided by
  ``s_j`` and ``w2``'s input ``j`` is multiplied by ``s_j``. The scale is
  ``|act_j|^alpha`` of the recorded ``w2`` inputs, i.e. the routed
  ``weight * silu(clamp(w1 x)) * clamp(w3 x)``. ``alpha`` in ``[0, 1]`` is
  searched by quantizing the candidate pair the way it is deployed (INT8
  per-token activations, INT4 per-channel SSZ weights) and comparing with the
  float product. Ties go to the larger ``alpha``.
* ``norm-linear``: the norm output is divided by ``s`` and every consumer's
  input channel is multiplied by ``s``. The scale is
  ``max|act|^alpha / max|W|^-beta``; the search follows the FlexSmooth order
  (``alpha`` with ``beta = 1 - alpha``, then ``beta``) with an INT8 proxy on
  both sides.

The reference msModelSlim recipe applies ``up-down`` to the routed experts
only and ``norm-linear`` to ``attn_norm`` and ``attn.q_norm`` only.
"""

import math

import torch
from compressed_tensors.quantization import QuantizationArgs, quantize

from llmcompressor.modifiers.quantization.ssz.observer import _ssz_qparams
from llmcompressor.modifiers.transform.flex_smooth import search as smooth_search

INT4_PER_CHANNEL = QuantizationArgs(
    num_bits=4, type="int", strategy="channel", symmetric=True, dynamic=False
)
INT4_MAX = 7
INT4_MIN = -8
SCALE_FLOOR = 1e-5
EXPERT_ALPHAS = tuple(i / 20 for i in range(21))


class ActivationRecorder:
    """Forward pre-hook that keeps the first positional input of a module."""

    def __init__(self):
        self.values: list[torch.Tensor] = []

    def __call__(self, module, args) -> None:
        if not args:
            raise TypeError(
                f"{type(module).__name__} takes its activation as a keyword only"
            )
        self.record(args[0])

    def record(self, value: torch.Tensor) -> None:
        self.values.append(value.detach().cpu())

    def record_output(self, _module, _args, output: torch.Tensor) -> None:
        self.record(output)

    def concatenated(self) -> torch.Tensor:
        """All recorded inputs as one ``[tokens, channels]`` matrix.

        A module that no calibration token reached has no records; an empty
        ``[0, 0]`` matrix is returned so callers can skip it.
        """
        if not self.values:
            return torch.empty(0, 0)
        return torch.cat(
            [value.reshape(-1, value.shape[-1]) for value in self.values], dim=0
        )

    def row_count(self) -> int:
        """How many rows :meth:`concatenated` would hold, without concatenating."""
        return sum(value.numel() // value.shape[-1] for value in self.values)


def _search_tokens(activations: torch.Tensor, limit: int) -> torch.Tensor:
    """Keep at most ``limit`` evenly spaced rows of a CPU activation matrix."""
    if limit <= 0 or activations.shape[0] <= limit:
        return activations
    picks = torch.linspace(0, activations.shape[0] - 1, limit).round().long()
    return activations[picks]


def _int4_fake_quant(weight: torch.Tensor, step: int) -> torch.Tensor:
    """Per-channel symmetric INT4 with an SSZ-fitted scale, as deployed for ``w2``."""
    scale, _ = _ssz_qparams(weight, INT4_PER_CHANNEL, step)
    codes = (weight / scale).round().clamp(INT4_MIN, INT4_MAX)
    return codes * scale


def _export_int4(weight: torch.Tensor, step: int) -> torch.Tensor:
    """Fit and round in the export dtype, then reconstruct in FP32."""
    scale, zero = _ssz_qparams(weight, INT4_PER_CHANNEL, step)
    codes = quantize(weight, scale, zero, INT4_PER_CHANNEL)
    return codes.float() * scale.float()


def _token_int8(value: torch.Tensor) -> torch.Tensor:
    # A zero row (e.g. a zero routing weight) has no quantization error.
    return torch.where(value == 0, 0.0, smooth_search._row_int8(value))


def search_up_down_alpha(
    activations: torch.Tensor,
    weight: torch.Tensor,
    step: int,
    *,
    up_outputs: torch.Tensor | None = None,
    swiglu_limit: float = 0.0,
) -> tuple[float, list[float]]:
    """Search ``alpha`` for the ``w2`` input ``activations`` and the ``w2`` ``weight``.

    Evaluate the deployed scale and clamp against the original float output.
    """
    magnitude = activations.abs().mean(dim=0)
    if swiglu_limit > 0:
        if up_outputs is None or up_outputs.shape != activations.shape:
            raise ValueError(
                "clamped expert search needs the raw up projection outputs"
            )
        up_magnitude = up_outputs.to(activations).abs()
        clamped_up = up_magnitude.clamp(max=swiglu_limit).clamp_min(
            torch.finfo(activations.dtype).tiny
        )
    golden = activations @ weight.T
    reference = golden.square().mean().sqrt().clamp_min(torch.finfo(torch.float32).eps)

    losses = []
    for alpha in EXPERT_ALPHAS:
        scale = magnitude.pow(alpha).clamp_min(SCALE_FLOOR)
        scaled_activations = activations / scale
        if swiglu_limit > 0:
            # Undo the original clamp and account for clamp(up / scale, L).
            scaled_activations *= (
                torch.minimum(up_magnitude, swiglu_limit * scale) / clamped_up
            )
        quantized = (
            _token_int8(scaled_activations) @ _int4_fake_quant(weight * scale, step).T
        )
        losses.append(((quantized - golden).square().mean().sqrt() / reference).item())
    best_loss, best_alpha = math.inf, 0.0
    for index, loss in enumerate(losses):
        # Later candidates tie-win, so the larger alpha is kept on equal loss.
        if math.isfinite(loss) and loss <= best_loss:
            best_loss, best_alpha = loss, EXPERT_ALPHAS[index]
    if not math.isfinite(best_loss):
        raise smooth_search.NoFiniteCandidateError(
            "up-down search has no finite candidate"
        )
    return best_alpha, losses


@torch.no_grad()
def search_up_down(
    activations: torch.Tensor,
    weight: torch.Tensor,
    *,
    search_step: int = 10,
    up_outputs: torch.Tensor | None = None,
    swiglu_limit: float = 0.0,
) -> dict:
    """Search the ``up-down`` scale of one expert without touching its weights.

    ``activations`` is the ``[tokens, intermediate]`` input of ``w2`` and
    ``weight`` the float ``w2`` weight, both on the device that runs the
    search. Returns the chosen ``alpha``, the ``scale`` to apply and the
    search losses; the tensors are given back on the host so the search can
    run in a worker process on another device.
    """
    activations = activations.to(weight.device, torch.float32)
    alpha, losses = search_up_down_alpha(
        activations,
        weight,
        search_step,
        up_outputs=up_outputs,
        swiglu_limit=swiglu_limit,
    )
    scale = activations.abs().mean(dim=0).pow(alpha).clamp_min(SCALE_FLOOR)
    return {"alpha": alpha, "scale": scale.cpu(), "losses": losses}


@torch.no_grad()
def rerank_expert(
    coarse, activations, w2, x, routes, w1, w3, swiglu_limit, expert_step
) -> dict:
    """Re-score the best three w2 candidates and identity on the same routed rows."""
    losses = coarse["losses"]
    finite = [i for i, loss in enumerate(losses) if math.isfinite(loss)]
    best = sorted(finite, key=lambda i: (losses[i], -i))[:3]
    activations = activations.to(w2.device, torch.float32)
    magnitude = activations.abs().mean(dim=0)
    golden = activations @ w2.float().T
    reference = golden.square().mean().sqrt().clamp_min(torch.finfo(torch.float32).eps)

    # w1 and the input quantizer are independent of the candidate scale.
    inputs = _token_int8(x.to(w2.device, torch.float32))
    gate = inputs @ _export_int4(w1, expert_step).T
    if swiglu_limit > 0:
        gate.clamp_(max=swiglu_limit)
    gate = torch.nn.functional.silu(gate)
    routes = routes.to(w2.device, torch.float32)
    candidates = []
    for index in sorted({0, *best}):
        alpha = EXPERT_ALPHAS[index]
        scale = magnitude.pow(alpha).clamp_min(SCALE_FLOOR)
        # Round the smoothed matrices exactly as apply_up_down does on copy_.
        up_weight = (w3.float() / scale[:, None]).to(w3.dtype)
        down_weight = (w2.float() * scale).to(w2.dtype)
        up = inputs @ _export_int4(up_weight, expert_step).T
        if swiglu_limit > 0:
            up.clamp_(-swiglu_limit, swiglu_limit)
        hidden = _token_int8(gate * up * routes)
        output = hidden @ _export_int4(down_weight, expert_step).T
        loss = ((output - golden).square().mean().sqrt() / reference).item()
        if math.isfinite(loss):
            candidates.append({"alpha": alpha, "loss": loss})
    if not candidates:
        raise smooth_search.NoFiniteCandidateError("no finite expert reconstruction")
    winner = min(candidates, key=lambda item: (item["loss"], -item["alpha"]))
    alpha = winner["alpha"]
    return {
        "alpha": alpha,
        "scale": magnitude.pow(alpha).clamp_min(SCALE_FLOOR).cpu(),
        "rerank": {"coarse_alpha": coarse["alpha"], "candidates": candidates},
    }


@torch.no_grad()
def apply_up_down(w3, w2, weight: torch.Tensor, scale: torch.Tensor) -> None:
    """Smooth an expert in place.

    ``w3``'s output channels are divided by ``scale`` and ``w2``'s input channels are
    multiplied by it.

    ``weight`` is the float ``w2`` weight the ``scale`` was searched for.
    """
    scale = scale.to(weight.device)
    w2.weight.copy_(weight * scale)
    w3.weight.copy_(w3.weight.detach().float() / scale.unsqueeze(-1))


@torch.no_grad()
def smooth_up_down(
    w3,
    w2,
    activations: torch.Tensor,
    *,
    search_step: int = 10,
    up_outputs: torch.Tensor | None = None,
    swiglu_limit: float = 0.0,
) -> dict:
    """Smooth one expert in place from the recorded inputs of its ``w2``.

    ``activations`` is ``[tokens, intermediate]`` on the device of the weights.
    Returns the chosen ``alpha``, the applied scale and the search losses.
    """
    if activations.shape[0] == 0:
        return {"alpha": None, "scale": None, "losses": []}
    weight = w2.weight.detach().float()
    result = search_up_down(
        activations,
        weight,
        search_step=search_step,
        up_outputs=up_outputs,
        swiglu_limit=swiglu_limit,
    )
    apply_up_down(w3, w2, weight, result["scale"])
    return result


@torch.no_grad()
def smooth_norm_linear(
    norm, consumers, activations: torch.Tensor, *, search_tokens: int = 8192
) -> dict:
    """Smooth a norm and its consumers in place from the recorded norm output.

    ``activations`` is ``[tokens, channels]`` on CPU. At most ``search_tokens``
    evenly spaced rows take part in the search and in the applied statistics;
    a non-positive ``search_tokens`` uses every row.
    """
    activations = _search_tokens(activations, search_tokens).to(
        norm.weight.device, torch.float32
    )
    weights = [consumer.weight.detach().float() for consumer in consumers]
    if any(weight.shape[1] != activations.shape[1] for weight in weights):
        raise ValueError("a norm consumer does not read the norm output width")
    # Like the reference, the consumers' weights are joined into one matrix for
    # the search, so the loss compares the reconstruction of all their outputs
    # together.
    joined = torch.cat(weights, dim=0)

    def loss(alpha: float, beta: float) -> float:
        return smooth_search.reconstruction_loss(activations, joined, alpha, beta)

    result = smooth_search._search_candidates(loss)
    activation_max = activations.abs().amax(dim=0)
    weight_max = joined.abs().amax(dim=0)
    scale = smooth_search.smooth_scale(
        activation_max, weight_max, result.alpha, result.beta
    )

    for consumer, weight in zip(consumers, weights):
        consumer.weight.copy_(weight * scale)
    # The gain left the consumers when the norm was fused; it now carries the
    # inverse of the smoothing scale.
    norm.weight.copy_(norm.weight.detach().float() / scale)
    return {
        "alpha": result.alpha,
        "beta": result.beta,
        "scale": scale.cpu(),
        "loss": result.loss,
    }
