"""Tests for the MXFP8 mse_round observer."""

import math

import pytest
import torch
from compressed_tensors.quantization import preset_name_to_scheme
from compressed_tensors.quantization.quant_args import QuantizationArgs
from compressed_tensors.quantization.utils import calculate_qparams
from compressed_tensors.registry import standardize_lookup_name

from llmcompressor.observers import Observer
from llmcompressor.observers.helpers import flatten_for_calibration
from llmcompressor.observers.mx_round import (
    MXFP8MseRoundObserver,
    _mxfp8_qdq,
    mxfp8_mse_round_adjust,
)

# MXFP8 (E4M3) format constants, shared with the reference implementation.
_EMAX = 8
_MAX_NORM = 448.0
_MIN_PRIVATE_EXP = -6
_SCALE_EMAX = 127


def _mxfp8_args(observer: str | None = None, **overrides) -> QuantizationArgs:
    """Default MXFP8 weight quantization args for observer tests.

    Mirrors the weights args of the ``MXFP8A16`` preset: GROUP strategy
    with 32-value blocks and uint8 (E8M0) shared scales.
    """
    kwargs = dict(
        num_bits=8,
        type="float",
        symmetric=True,
        strategy="group",
        group_size=32,
        scale_dtype=torch.uint8,
    )
    if observer is not None:
        kwargs["observer"] = observer
    kwargs.update(overrides)
    return QuantizationArgs(**kwargs)


def _e8m0(scale: torch.Tensor) -> torch.Tensor:
    """Decode float power-of-two MX scales to their biased E8M0 exponents."""
    return (127 + torch.log2(scale)).round().to(torch.int32)


@torch.no_grad()
def _reference_shared_exp(block: torch.Tensor) -> int:
    """Independent per-block reference of msmodelslim's ``mse_round``.

    Transcribed directly from msmodelslim's ``MXWeightPerBlockMseRound`` and
    its MXFP8 kernel: candidates ``floor/ceil(log2(absmax)) - emax`` are each
    quantize-dequantized with a float32-scaled, half-away-rounded mantissa and
    compared by the mean squared error in the weight dtype. Deliberately
    shares no code with the observer under test.
    """
    fp32_min_normal = 2 ** (-127 + 1)
    absmax = block.abs().max().to(torch.float32)
    log_arg = absmax + fp32_min_normal * float(absmax == 0)
    log2v = torch.log2(log_arg)

    def _candidate(raw: torch.Tensor) -> float:
        raw = float(raw)
        if raw > _SCALE_EMAX:
            return float("nan")
        return max(raw, -_SCALE_EMAX)

    exp_up = _candidate(torch.ceil(log2v) - _EMAX)
    exp_down = _candidate(torch.floor(log2v) - _EMAX)

    def _qdq(exp: float) -> torch.Tensor:
        if not math.isfinite(exp):
            return torch.full_like(block, float("nan"))
        exp_t = torch.tensor(exp)
        inp = block.to(torch.float32)
        scaled = torch.ldexp(inp, (-exp_t).to(torch.int32).expand_as(inp))
        scaled = torch.where(inp == 0, torch.zeros_like(inp), scaled)
        private_exp = torch.floor(
            torch.log2(torch.abs(scaled) + (scaled == 0).to(torch.float32))
        )
        private_exp = private_exp.clip(min=_MIN_PRIVATE_EXP)
        bits = 3
        a = scaled / (2**private_exp) * (2**bits)
        a = torch.sign(a) * torch.floor(torch.abs(a) + 0.5)
        a = a / (2**bits) * (2**private_exp)
        a = torch.clamp(a, min=-_MAX_NORM, max=_MAX_NORM)
        return a.to(block.dtype) * torch.pow(2.0, exp_t.to(block.dtype))

    mse_up = (block - _qdq(exp_up)).pow(2).mean()
    mse_down = (block - _qdq(exp_down)).pow(2).mean()
    valid_up = torch.isfinite(mse_up)
    valid_down = torch.isfinite(mse_down)
    select_up = bool(valid_up) and (bool(mse_up < mse_down) or not bool(valid_down))
    return exp_up if select_up else exp_down


def _blocks(weight: torch.Tensor, args: QuantizationArgs) -> torch.Tensor:
    """Reshape a 2D weight into observer layout (1, out, in/32, 32)."""
    return flatten_for_calibration(weight, "weight", args)


class TestMxfp8Qdq:
    """Tests for the msmodelslim-faithful MXFP8 element encoding."""

    def test_exact_representable_values_round_trip(self):
        """Values on the E4M3 grid dequantize to themselves."""
        # 1.5 * 2^p is representable for every private exponent in range;
        # each row is one block with its own shared exponent.
        values = torch.tensor(
            [[1.5 * 2.0**-6, 1.5 * 2.0**-6], [1.5 * 2.0**3, 1.5 * 2.0**3]],
            dtype=torch.float32,
        )
        exp = torch.tensor([-6.0, 3.0])
        dequant = _mxfp8_qdq(values, exp)
        assert torch.allclose(dequant, values)

    def test_half_away_from_zero_rounding(self):
        """Ties round away from zero (not to even), matching msmodelslim.

        E4M3 has a 3-bit mantissa, so values in [1, 2) lie on a 0.125 grid.
        1.0625 is exactly halfway between 1.0 and 1.125; msmodelslim's
        ``floor(|x| + 0.5)`` rounds it to 1.125, whereas torch's
        round-to-nearest-even cast would give 1.0.
        """
        exp = torch.zeros(1)
        values = torch.tensor([[1.0625, -1.0625, 1.1875, -1.1875]], dtype=torch.float32)
        dequant = _mxfp8_qdq(values, exp)
        assert torch.equal(dequant, torch.tensor([[1.125, -1.125, 1.25, -1.25]]))

    def test_rne_cast_would_differ(self):
        """Guard: torch's own E4M3 cast rounds these ties to even.

        Documents why the observer cannot reuse ``fake_quantize`` / torch's
        ``float8_e4m3fn`` cast for the error comparison.
        """
        ties = torch.tensor([1.0625, 1.1875], dtype=torch.float32)
        cast = ties.to(torch.float8_e4m3fn).to(torch.float32)
        assert torch.equal(cast, torch.tensor([1.0, 1.25]))

    def test_clamps_to_max_norm(self):
        """Values beyond 448 saturate at +-448 for unit scale."""
        exp = torch.zeros(1)
        values = torch.tensor([[1000.0, -1000.0, 448.0]], dtype=torch.float32)
        dequant = _mxfp8_qdq(values, exp)
        assert torch.equal(dequant, torch.tensor([[448.0, -448.0, 448.0]]))

    def test_shared_exponent_scales_output(self):
        """A shared exponent of -3 yields steps of 2^-3 * (mantissa grid)."""
        exp = torch.tensor([-3.0])
        values = torch.tensor([[1.0, -0.5]], dtype=torch.float32)
        dequant = _mxfp8_qdq(values, exp)
        # 1.0 / 2^-3 = 8.0 -> representable -> dequantized back to 1.0
        assert torch.allclose(dequant, torch.tensor([[1.0, -0.5]]))


class TestMseRoundAdjust:
    """Tests for the two-candidate shared exponent selection."""

    def test_exact_power_of_two_absmax_keeps_that_exponent(self):
        """Candidates coincide when absmax is a power of two."""
        # absmax = 2^2 = 4 -> floor == ceil == 2 -> shared exp 2 - 8 = -6
        # -> adjusted absmax 2^(-6 + 8) = 4
        block = _blocks(torch.tensor([[4.0] + [1.0] * 31], dtype=torch.bfloat16), _mxfp8_args())
        adj_min, adj_max = mxfp8_mse_round_adjust(block, _mxfp8_args())
        assert adj_max.item() == 4.0
        assert adj_min.item() == -4.0

    def test_round_up_wins_when_absmax_would_be_clamped(self):
        """An absmax in the clamp region (448 * 2^k, 512 * 2^k) needs the
        larger scale.

        absmax = 480 lies between 448 and 512: the floor candidate (scale
        2^0) maps 480 to 480 > 448 and clamps it to 448, while the ceil
        candidate (scale 2^1) represents it exactly. With every element an
        outlier, rounding up must win (reference: mse_up = 0, mse_down = 32).
        """
        block = _blocks(torch.tensor([[480.0] + [240.0] * 31], dtype=torch.bfloat16), _mxfp8_args())
        adj_min, adj_max = mxfp8_mse_round_adjust(block, _mxfp8_args())
        assert adj_max.item() == 2.0 ** (1 + 8)

    def test_round_down_wins_when_errors_tie(self):
        """Outside the clamp region both candidates reproduce the block
        equally, and the tighter floor exponent is kept.

        Changing the shared exponent only shifts every private exponent, so
        the relative element grid is unchanged as long as nothing saturates.
        absmax = 2.2 is far below 448 * 2^1, so both candidates have equal
        error and msmodelslim's strict ``mse_up < mse_down`` keeps floor.
        """
        block = _blocks(torch.tensor([[2.2] + [0.01] * 31], dtype=torch.bfloat16), _mxfp8_args())
        adj_min, adj_max = mxfp8_mse_round_adjust(block, _mxfp8_args())
        # floor(log2(2.2)) = 1 -> shared exp 1 - 8 = -7 -> adjusted 2^1
        assert adj_max.item() == 2.0

    def test_round_down_wins_in_clamp_region_dominated_by_small_values(self):
        """A single clamped outlier among tiny values keeps the finer scale.

        absmax = 460 is just above 448: rounding up doubles the step of the
        31 small values (reference mse_up = 4.5) while floor only truncates
        the one outlier (mse_down = 4.5 too; the strict comparison keeps
        floor). This pins the tie-breaking direction.
        """
        block = _blocks(torch.tensor([[460.0] + [4.6] * 31], dtype=torch.bfloat16), _mxfp8_args())
        adj_min, adj_max = mxfp8_mse_round_adjust(block, _mxfp8_args())
        assert adj_max.item() == 2.0 ** (0 + 8)

    def test_all_zero_block_is_finite_and_clamped(self):
        """All-zero blocks must produce finite, in-range statistics."""
        block = torch.zeros(1, 32, dtype=torch.bfloat16)
        adj_min, adj_max = mxfp8_mse_round_adjust(block, _mxfp8_args())
        assert torch.isfinite(adj_max).all()
        assert torch.isfinite(adj_min).all()
        assert (adj_max >= 0).all()

    def test_matches_reference_on_random_bf16_blocks(self):
        """Every block's selected exponent matches the independent reference.

        Random bf16 weights with absmax spanning many magnitudes. Every
        eighth block gets its absmax placed inside the clamp region
        ``(448 * 2^k, 512 * 2^k)``, the only region where the two candidates
        differ, so both the round-up and the tie-to-floor paths are exercised.
        """
        torch.manual_seed(7)
        args = _mxfp8_args()
        weight = (torch.randn(64, 256) * 0.05).to(torch.bfloat16)
        # Force absmax of whole rows into the clamp region at various scales.
        scales = torch.pow(2.0, torch.arange(-6, 10, dtype=torch.float32))
        for row in range(0, 64, 8):
            k = scales[(row // 8) % scales.numel()]
            weight[row] = (
                torch.rand(256) * (500.0 * k)
                + (449.0 * k if (row // 8) % 2 == 0 else 0.0)
            ).to(torch.bfloat16)

        observed = _blocks(weight, args)  # (1, out, in/32, 32)
        adj_min, adj_max = mxfp8_mse_round_adjust(observed, args)

        scale, _ = calculate_qparams(adj_min, adj_max, args, global_scale=None)
        e8m0 = _e8m0(scale).reshape(-1)

        flat_blocks = observed.reshape(-1, 32)
        mismatch = []
        rounded_up = 0
        for idx, block in enumerate(flat_blocks):
            expected = 127 + _reference_shared_exp(block)
            rounded_up += int(expected) > 127 + int(
                torch.floor(torch.log2(block.abs().max().to(torch.float32)))
            ) - _EMAX
            if int(e8m0[idx]) != expected:
                mismatch.append((idx, int(e8m0[idx]), expected))
        assert not mismatch, f"{len(mismatch)} blocks differ from reference: {mismatch[:8]}"
        # Sanity: the fixture actually exercises the round-up path.
        assert rounded_up > 0

    def test_differs_from_minmax_in_the_tie_band(self):
        """Where they differ, mse_round keeps floor and minmax rounds up.

        Measured on bf16 weights, the two observers disagree only for
        ``absmax / 2^k`` in ``[1.75, 1.8125]`` (about 5% of blocks):

        - minmax's nearest-power-of-two threshold is 1.75, so it rounds
          these blocks up;
        - mse_round keeps the floor exponent. Above 1.8125 the floor
          candidate clamps the absmax hard enough that ceil wins on ties,
          but inside the band the two candidates tie and msmodelslim's
          strict ``mse_up < mse_down`` keeps floor.

        absmax = 455.5 = 1.78 * 256 pins the band.
        """
        args = _mxfp8_args()
        block = torch.tensor([[455.5] + [455.5 * 0.01] * 31], dtype=torch.bfloat16)
        observed = _blocks(block, args)

        _, adj_max = mxfp8_mse_round_adjust(observed, args)
        scale_mse, _ = calculate_qparams(-adj_max, adj_max, args, global_scale=None)

        obs_minmax = Observer.load_from_registry(
            "memoryless_minmax", base_name="weight", args=args
        )
        scale_minmax = obs_minmax(observed).get_qparams()["scale"]

        # floor(log2(455.5)) = 8 -> shared exponent 0 -> E8M0 127; minmax
        # rounds 455.5 (>= 1.75 * 256) up to 512 -> shared exponent 1 -> 128.
        assert int(_e8m0(scale_mse)) == 127
        assert int(_e8m0(scale_minmax)) == 128


class TestMXFP8MseRoundObserver:
    """Registration, validation, and qparams for the mxfp8_mse_round observer."""

    def test_registered_as_mxfp8_mse_round(self):
        """The observer loads under its mxfp8-specific name only."""
        args = _mxfp8_args(observer="mxfp8_mse_round")
        obs = Observer.load_from_registry(
            "mxfp8_mse_round", base_name="weight", args=args
        )
        assert isinstance(obs, MXFP8MseRoundObserver)

        names = Observer.registered_names()
        assert standardize_lookup_name("mxfp8_mse_round") in names
        assert standardize_lookup_name("mse_round") not in names

    @pytest.mark.parametrize(
        ("overrides", "match"),
        [
            ({"type": "int", "num_bits": 8}, "only supports FLOAT type"),
            ({"num_bits": 4}, "only supports 8-bit"),
            ({"num_bits": 6}, "only supports 8-bit"),
            ({"symmetric": False}, "only supports symmetric"),
            ({"strategy": "tensor_group"}, "only supports the GROUP strategy"),
            ({"group_size": 128}, "requires MXFP8 scale generation"),
            ({"scale_dtype": None}, "requires MXFP8 scale generation"),
        ],
    )
    def test_rejects_non_mxfp8_args(self, overrides, match):
        """Args that do not describe MXFP8 (GROUP, 32-value, uint8) must raise."""
        args = _mxfp8_args(observer="mxfp8_mse_round", **overrides)
        with pytest.raises(ValueError, match=match):
            Observer.load_from_registry(
                "mxfp8_mse_round", base_name="weight", args=args
            )

    def test_mxfp8a16_preset_produces_power_of_two_scales(self):
        """The documented recipe path yields positive power-of-two MX scales."""
        args = preset_name_to_scheme("MXFP8A16", ["Linear"]).weights
        args = args.model_copy(update={"observer": "mxfp8_mse_round"})

        torch.manual_seed(11)
        module = torch.nn.Linear(64, 32).to(torch.bfloat16)
        obs = Observer.load_from_registry(
            "mxfp8_mse_round", base_name="weight", args=args
        )
        qparams = obs(module.weight).get_qparams()
        scale, zero_point = qparams["scale"], qparams["zero_point"]

        assert torch.isfinite(scale).all()
        assert (scale > 0).all()
        log2_scales = torch.log2(scale)
        assert torch.allclose(log2_scales, torch.round(log2_scales), atol=1e-6)
        assert torch.equal(zero_point, torch.zeros_like(zero_point))
        assert qparams["global_scale"] is None

    def test_selected_exponent_is_preserved_by_calculate_qparams(self):
        """calculate_qparams must emit exactly the selected E8M0 exponent.

        The adjusted absmax is an exact power of two, so the nearest-power-
of-two rounding inside generate_mx_scales must be the identity on it.
        """
        torch.manual_seed(5)
        args = _mxfp8_args(observer="mxfp8_mse_round")
        weight = (torch.randn(8, 128) * 3.0).to(torch.bfloat16)
        observed = _blocks(weight, args)

        adj_min, adj_max = mxfp8_mse_round_adjust(observed, args)
        selected = torch.log2(adj_max).round().to(torch.int32) - _EMAX
        scale, _ = calculate_qparams(adj_min, adj_max, args, global_scale=None)

        assert torch.equal(_e8m0(scale), 127 + selected)

    def test_weight_observed_once(self):
        """Weight observers should not update statistics on re-observation."""
        args = _mxfp8_args(observer="mxfp8_mse_round")
        obs = Observer.load_from_registry(
            "mxfp8_mse_round", base_name="weight", args=args
        )
        tensor = torch.randn(16, 64)
        obs(tensor)
        first_max = obs.max_vals.clone()
        obs(tensor * 100)
        assert torch.equal(obs.max_vals, first_max)

    def test_exponent_at_e8m0_limit_stays_finite(self):
        """Shared exponents near the top of the E8M0 range stay finite.

        absmax = 1.5 * 2^120: floor(log2) = 120 -> shared exponent 112, close
        to the E8M0 maximum of 127. The block is uniform, so neither
        candidate clamps anything (1.5 * 2^120 / 2^112 = 384 < 448), the two
        errors tie and floor is kept. The result must be a finite,
        representable scale with that exponent.
        """
        args = _mxfp8_args()
        block = torch.full((1, 32), 1.5 * 2.0**120, dtype=torch.float32)
        observed = _blocks(block, args)
        adj_min, adj_max = mxfp8_mse_round_adjust(observed, args)
        assert torch.isfinite(adj_max).all()
        assert torch.isfinite(adj_min).all()
        assert adj_max.item() == 2.0 ** (112 + 8)

    def test_all_zero_block_selects_minimum_exponent(self):
        """All-zero blocks fall to the E8M0 floor of -127."""
        block = torch.zeros(1, 32, dtype=torch.bfloat16)
        adj_min, adj_max = mxfp8_mse_round_adjust(block, _mxfp8_args())
        assert adj_max.item() == 2.0 ** (-127 + 8)
