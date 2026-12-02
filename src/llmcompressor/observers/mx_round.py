"""
mse_round observer for MXFP8 per-block weight quantization.

Implements the ``mse_round`` shared-exponent selection used by msmodelslim
for ``W8A8_MXFP8`` weights: for every 32-value block the shared exponent is
chosen between the two candidates bracketing the block absmax,

    e_down = floor(log2(absmax)) - e_max
    e_up   = ceil(log2(absmax))  - e_max          (e_max = 8 for E4M3)

by quantize-dequantizing the block with each candidate scale and keeping the
one with the lower mean squared reconstruction error. The two candidates only
differ when ``absmax`` is not an exact power of two; for exact powers of two
both candidates coincide and the block keeps that exponent. A candidate whose
scale exponent would overflow the E8M0 range is invalid and always loses the
comparison; the selected exponent is clamped to ``[-127, 127]``.

The element encoding used for the error comparison reproduces msmodelslim's
MXFP8 kernel exactly (see :func:`_mxfp8_qdq`): scaling in float32 with
``ldexp``, a private exponent floored at ``-6``, a mantissa rounded with
``floor(|x| + 0.5)`` (round-half-away-from-zero), clamping to ``+-448``, and
dequantization back in the observed dtype. This matters because the candidate
choice is decided on near-tie values, where the rounding mode flips the
winner.

The observer produces ``min_vals`` / ``max_vals`` that, when fed into
``calculate_qparams`` for a FLOAT type with GROUP strategy (the MXFP8
scheme), yield the selected shared exponent. The trick: set
``adjusted_absmax = 2^(e* + e_max)`` so that
``floor(log2(adjusted_absmax)) == e* + e_max``, which cancels the
``- e_max`` inside ``generate_mx_scales`` to yield ``E8M0 = 127 + e*``.
Because the adjusted absmax is an exact power of two, the nearest-power-of-two
rounding inside ``generate_mx_scales`` is the identity on it.

A single observer is provided, specific to MXFP8 (E4M3 elements with
32-value blocks and E8M0 shared exponents):

- ``mxfp8_mse_round``: :class:`Observer` that performs the two-candidate
  search described above. It is data-free (depends only on the weights) and
  memoryless.

Usage::

    QuantizationModifier(
        targets="Linear",
        scheme="MXFP8A16",
        weight_observer="mxfp8_mse_round",
        ignore=["lm_head"],
    )
"""

import torch
from compressed_tensors.quantization import (
    QuantizationArgs,
    QuantizationStrategy,
    QuantizationType,
)
from compressed_tensors.quantization.utils.mxfp_utils import (
    should_generate_mx_scales,
)

from llmcompressor.observers.base import MinMaxTuple, Observer

__all__ = ["MXFP8MseRoundObserver", "mxfp8_mse_round_adjust", "_mxfp8_qdq"]


# MXFP8 format constants (E4M3: ebits=4, mbits=5, block_size=32)
_MXFP8_EBITS = 4
_MXFP8_MBITS = 5
_MXFP8_EMAX = 2 ** (_MXFP8_EBITS - 1)  # = 8
_MXFP8_MAX_NORM = 448.0
# Smallest private exponent of the element format (msmodelslim's ``min_exp``).
_MXFP8_MIN_PRIVATE_EXP = -(2 ** (_MXFP8_EBITS - 1)) + 2  # = -6
_MXFP8_SCALE_BITS = 8  # E8M0 shared exponent
_MXFP8_SCALE_EMAX = 2 ** (_MXFP8_SCALE_BITS - 1) - 1  # = 127
# Smallest positive normal float32; keeps log2 finite for all-zero blocks.
_FP32_MIN_NORMAL = 2 ** (-127 + 1)


def _validate_mxfp8_args(args: QuantizationArgs) -> None:
    """Validate that the quantization args describe MXFP8 weights.

    mse_round only applies to the MXFP8 format: the candidate exponents are
    derived from the E4M3 element range, and the min/max adjustment trick
    assumes 32-value blocks with E8M0 shared exponents.

    :param args: quantization args to validate
    :raises ValueError: if any format constraint is violated
    """
    if args.type != QuantizationType.FLOAT:
        raise ValueError(
            f"mxfp8_mse_round only supports FLOAT type (MXFP8), got {args.type}"
        )
    if args.num_bits != 8:
        raise ValueError(
            f"mxfp8_mse_round only supports 8-bit (E4M3), got {args.num_bits} bits"
        )
    if not args.symmetric:
        raise ValueError("mxfp8_mse_round only supports symmetric quantization")
    if args.strategy != QuantizationStrategy.GROUP:
        raise ValueError(
            f"mxfp8_mse_round only supports the GROUP strategy used by the MXFP8 "
            f"scheme, got {args.strategy}"
        )
    if not should_generate_mx_scales(args):
        raise ValueError(
            "mxfp8_mse_round requires MXFP8 scale generation (group_size=32 with "
            f"scale_dtype=uint8), got group_size={args.group_size}, "
            f"scale_dtype={args.scale_dtype}"
        )


@torch.no_grad()
def _mxfp8_qdq(values: torch.Tensor, shared_exp: torch.Tensor) -> torch.Tensor:
    """Quantize-dequantize ``values`` as MXFP8 with per-block shared exponents.

    Reproduces msmodelslim's ``mxfp_per_block_quantize`` +
    ``mxfp_per_block_dequantize`` for the error comparison in
    :func:`mxfp8_mse_round_adjust`.

    :param values: block values of shape ``(..., block_size)`` in the weight
        dtype (bfloat16 / float16 / float32)
    :param shared_exp: per-block shared exponents, broadcastable to
        ``values.shape[:-1]``
    :return: dequantized values in the weight dtype
    """
    orig_dtype = values.dtype
    inp = values.to(torch.float32)
    # Right-align the exponents with the leading (block) dims of the values so
    # they broadcast (a singleton leading dim stands for the observation axis).
    while shared_exp.dim() < values.dim() - 1:
        shared_exp = shared_exp.unsqueeze(0)

    # 0 values stay 0 even when the shared exponent is non-finite (an invalid
    # candidate); ldexp avoids materializing fp32 subnormals for small exponents.
    exponents = (-shared_exp).to(torch.int32).unsqueeze(-1)
    scaled = torch.ldexp(inp, exponents)
    inp = torch.where(
        inp == 0, torch.zeros((), dtype=inp.dtype, device=inp.device), scaled
    )

    private_exp = torch.floor(torch.log2(torch.abs(inp) + (inp == 0).to(inp.dtype)))
    # msmodelslim floors the private exponent at the format's minimum.
    private_exp = private_exp.clamp(min=_MXFP8_MIN_PRIVATE_EXP)

    bits = _MXFP8_MBITS - 2
    a = inp / torch.pow(2.0, private_exp) * (2**bits)
    # round-half-away-from-zero on the mantissa
    a = torch.sign(a) * torch.floor(torch.abs(a) + 0.5)
    a = a / (2**bits) * torch.pow(2.0, private_exp)
    a = torch.clamp(a, min=-_MXFP8_MAX_NORM, max=_MXFP8_MAX_NORM)

    # Dequantize in the weight dtype, as msmodelslim does
    # (``quant_inp * 2**shared_exp`` in the storage dtype).
    dequant = a.to(orig_dtype) * torch.pow(2.0, shared_exp).to(orig_dtype).unsqueeze(-1)
    return dequant


@torch.no_grad()
def mxfp8_mse_round_adjust(
    observed: torch.Tensor,
    args: QuantizationArgs | None = None,
) -> MinMaxTuple:
    """Select the MXFP8 shared exponent of every block by two-candidate MSE.

    ``observed`` holds whole quantization groups along the last dimension
    (shape ``(num_observations, *qparam_shape, group_size)``). For each group
    the two exponents bracketing the group absmax are evaluated with a
    quantize-dequantize pass and the one with the lower mean squared error is
    kept.

    :param observed: weight values grouped along the last dimension
    :param args: unused; accepted so the signature matches other MX observers
    :return: per-group ``(min_vals, max_vals)`` whose absmax is the exact
        power of two ``2^(e* + e_max)``
    """
    # Statistics are reduced over the observation dimension; the error
    # comparison is then computed per group on the observed values.
    absmax = observed.abs().amax(dim=(0, -1))

    # Early return for empty tensors (e.g. ignored modules)
    if absmax.numel() == 0:
        return absmax.clone(), absmax.clone()

    orig_dtype = absmax.dtype

    # Candidate exponents bracket the absmax. The exponent/fractional split
    # of log2 is computed in float32 so bf16/fp16 weights keep the exact
    # power-of-two test.
    absmax_f32 = absmax.to(torch.float32)
    log_arg = absmax_f32 + _FP32_MIN_NORMAL * (absmax_f32 == 0).to(torch.float32)
    log2v = torch.log2(log_arg)
    e_down = torch.floor(log2v) - _MXFP8_EMAX
    e_up = torch.ceil(log2v) - _MXFP8_EMAX

    # msmodelslim marks candidates above the E8M0 range as NaN (they always
    # lose the comparison) and clamps candidates below it. Track validity
    # explicitly instead of propagating NaN through the element encoding.
    up_valid = e_up <= _MXFP8_SCALE_EMAX
    down_valid = e_down <= _MXFP8_SCALE_EMAX
    e_down = e_down.clamp(min=-_MXFP8_SCALE_EMAX, max=_MXFP8_SCALE_EMAX)
    e_up = e_up.clamp(min=-_MXFP8_SCALE_EMAX, max=_MXFP8_SCALE_EMAX)

    # Errors are computed in the weight dtype, as msmodelslim does
    # (``weight - dequant`` stays bfloat16 before the squared mean). The
    # per-group exponents broadcast over the leading observation dimension.
    mse_up = (observed - _mxfp8_qdq(observed, e_up)).pow(2).mean(dim=-1)
    mse_down = (observed - _mxfp8_qdq(observed, e_down)).pow(2).mean(dim=-1)
    # Reduce the observation dimension (a singleton for weights).
    if mse_up.dim() > absmax.dim():
        mse_up = mse_up.mean(dim=0)
        mse_down = mse_down.mean(dim=0)
    mse_up = mse_up.to(torch.float32)
    mse_down = mse_down.to(torch.float32)

    # msmodelslim: ``valid = isfinite(mse)``; an invalid candidate never wins.
    valid_up = torch.isfinite(mse_up) & up_valid
    valid_down = torch.isfinite(mse_down) & down_valid
    select_up = valid_up & ((mse_up < mse_down) | ~valid_down)

    shared_exp = torch.where(select_up, e_up, e_down).to(torch.float32)

    # adjusted_absmax = 2^(shared_exp + e_max), which forces generate_mx_scales
    # to produce E8M0 = 127 + shared_exp. generate_mx_scales computes
    # 127 + floor(log2(scale)) - 8, so floor(log2(2^(shared_exp + 8))) cancels
    # the -8. Computed in float32 (bfloat16/float16 underflow for small
    # exponents), then cast back to the observed dtype.
    adjusted_absmax = torch.pow(2.0, shared_exp + _MXFP8_EMAX).to(orig_dtype)

    return -adjusted_absmax, adjusted_absmax


@Observer.register("mxfp8_mse_round")
class MXFP8MseRoundObserver(Observer):
    """MXFP8 shared-exponent observer with a two-candidate MSE search.

    For every block the shared exponent is chosen between
    ``floor(log2(absmax)) - 8`` and ``ceil(log2(absmax)) - 8`` by comparing the
    mean squared quantize-dequantize error of the two candidates. The result
    is written back as an exact power of two so that ``calculate_qparams``
    emits the selected exponent unchanged (see :func:`mxfp8_mse_round_adjust`).

    The observer is data-free (uses only the weights) and memoryless.

    Usage::

        QuantizationModifier(
            targets="Linear",
            scheme="MXFP8A16",
            weight_observer="mxfp8_mse_round",
            ignore=["lm_head"],
        )
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        _validate_mxfp8_args(self.args)

    def update_statistics_from_observed(self, observed: torch.Tensor) -> None:
        # observed shape: (num_observations, *qparam_shape, group_size)
        self.min_vals, self.max_vals = mxfp8_mse_round_adjust(observed, self.args)
