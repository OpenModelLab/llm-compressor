import pytest
import torch
from compressed_tensors.compressors import compress_module
from compressed_tensors.quantization import preset_name_to_scheme

from llmcompressor.entrypoints.model_free.lifecycle import (
    calibrate_weight,
    initialize_quantized_linear,
)
from llmcompressor.entrypoints.model_free.mxfp_dequantizer import (
    FP4_E2M1_VALUES,
    MXFPDequantizer,
    dequantize_mxfp4_weight,
    dequantize_mxfp8_block_weight,
    dequantize_mxfp8_group_weight,
    e8m0_to_power_of_two,
)

ROWS, GROUP = 8, 32
COLS = 4 * GROUP  # four scale groups along the input dimension


def _normalize_negative_zero(packed: torch.Tensor) -> torch.Tensor:
    """compressed_tensors writes -0 (code 8) as +0; align the expectation."""
    low = packed & 0x0F
    high = packed >> 4
    low = torch.where(low == 8, torch.zeros_like(low), low)
    high = torch.where(high == 8, torch.zeros_like(high), high)
    return (high << 4) | low


def _packed_fp4(seed: int):
    """Random packed FP4 payload and E8M0 scales in the official layout."""
    generator = torch.Generator().manual_seed(seed)
    packed = torch.randint(
        0, 256, (ROWS, COLS // 2), generator=generator, dtype=torch.uint8
    )
    exponents = torch.randint(
        -6, 3, (ROWS, COLS // GROUP), generator=generator, dtype=torch.int16
    )
    return packed, (exponents + 127).to(torch.uint8)


def _reference_decode(packed: torch.Tensor, scale_u8: torch.Tensor) -> torch.Tensor:
    lut = torch.tensor(FP4_E2M1_VALUES, dtype=torch.float32)
    low = lut[(packed & 0x0F).long()]
    high = lut[(packed >> 4).long()]
    values = torch.stack((low, high), dim=-1).reshape(ROWS, COLS)
    scales = torch.exp2(scale_u8.to(torch.int16).float() - 127)
    return (values.reshape(ROWS, COLS // GROUP, GROUP) * scales.unsqueeze(-1)).reshape(
        ROWS, COLS
    )


def test_e8m0_to_power_of_two_accepts_byte_and_float8_storage():
    raw = torch.tensor([120, 127, 129], dtype=torch.uint8)
    expected = torch.tensor([2.0**-7, 1.0, 4.0])
    assert torch.equal(e8m0_to_power_of_two(raw), expected)
    assert torch.equal(e8m0_to_power_of_two(raw.view(torch.float8_e8m0fnu)), expected)
    with pytest.raises(TypeError):
        e8m0_to_power_of_two(raw.float())


def test_register_e8m0_dtype_fills_meta_loader_dtype_table():
    from compressed_tensors.utils.safetensors_load import str_to_torch_dtype

    assert str_to_torch_dtype["F8_E8M0"] is torch.float8_e8m0fnu


def test_dequantize_mxfp4_weight_matches_low_nibble_first_reference():
    packed, scale = _packed_fp4(seed=0)
    decoded = dequantize_mxfp4_weight(packed, scale)
    assert decoded.dtype == torch.bfloat16 and decoded.shape == (ROWS, COLS)
    # Every FP4 code is a small multiple of a power of two, so bf16 is exact.
    assert torch.equal(decoded.float(), _reference_decode(packed, scale))


def test_dequantize_mxfp4_weight_handles_int8_and_float8_e8m0_scale_storage():
    packed, scale = _packed_fp4(seed=1)
    expected = _reference_decode(packed, scale)
    int8_packed = packed.view(torch.int8)
    e8m0_scale = scale.view(torch.float8_e8m0fnu)
    assert torch.equal(
        dequantize_mxfp4_weight(int8_packed, e8m0_scale).float(), expected
    )


def test_dequantize_mxfp4_negative_zero_decodes_to_zero():
    packed = torch.full((1, GROUP), 0x88, dtype=torch.uint8)  # every nibble is -0
    scale = torch.full((1, GROUP * 2 // GROUP), 127, dtype=torch.uint8)
    assert torch.equal(
        dequantize_mxfp4_weight(packed, scale), torch.zeros(1, GROUP * 2)
    )


def test_dequantize_mxfp4_weight_rejects_mismatched_scale_shape():
    packed, _ = _packed_fp4(seed=2)
    with pytest.raises(ValueError):
        dequantize_mxfp4_weight(
            packed, torch.full((ROWS, COLS // GROUP + 1), 127, dtype=torch.uint8)
        )


def test_dequantize_mxfp8_block_weight_matches_reference():
    generator = torch.Generator().manual_seed(3)
    weight = torch.randn(ROWS * 4, COLS * 4, generator=generator).to(
        torch.float8_e4m3fn
    )
    scale = torch.randint(
        -3, 4, (ROWS * 4 // 32, COLS * 4 // 32), generator=generator, dtype=torch.int16
    )
    scale_u8 = (scale + 127).to(torch.uint8)
    decoded = dequantize_mxfp8_block_weight(weight, scale_u8)
    scales = torch.exp2(scale.float())
    expected = (
        weight.float().reshape(ROWS * 4 // 32, 32, COLS * 4 // 32, 32)
        * scales[:, None, :, None]
    ).reshape(ROWS * 4, COLS * 4)
    assert torch.equal(decoded.float(), expected.to(torch.bfloat16).float())


def test_dequantize_mxfp8_group_weight_matches_reference():
    generator = torch.Generator().manual_seed(4)
    weight = torch.randn(ROWS, COLS, generator=generator).to(torch.float8_e4m3fn)
    scale = torch.randint(
        -3, 4, (ROWS, COLS // GROUP), generator=generator, dtype=torch.int16
    )
    scale_u8 = (scale + 127).to(torch.uint8)
    decoded = dequantize_mxfp8_group_weight(weight, scale_u8)
    expected = (
        weight.float().reshape(ROWS, COLS // GROUP, GROUP)
        * torch.exp2(scale.float()).unsqueeze(-1)
    ).reshape(ROWS, COLS)
    assert torch.equal(decoded.float(), expected.to(torch.bfloat16).float())


def _expert_tensors(seed: int):
    packed, scale = _packed_fp4(seed)
    return {
        "layers.0.ffn.experts.0.w1.weight": packed,
        "layers.0.ffn.experts.0.w1.scale": scale,
        "layers.0.attn_norm.weight": torch.randn(ROWS),
    }


def test_dequantizer_process_decodes_target_and_drops_scale():
    tensors = _expert_tensors(seed=5)
    converter = MXFPDequantizer()
    out = converter.process(tensors)
    assert "layers.0.ffn.experts.0.w1.scale" not in out
    assert out["layers.0.ffn.experts.0.w1.weight"].shape == (ROWS, COLS)
    assert out["layers.0.ffn.experts.0.w1.weight"].dtype == torch.bfloat16
    assert "layers.0.attn_norm.weight" in out


def test_dequantizer_validate_runs_on_meta_tensors():
    meta = {
        name: torch.empty(t.shape, dtype=t.dtype, device="meta")
        for name, t in _expert_tensors(seed=6).items()
    }
    out = MXFPDequantizer().validate(meta)
    weight = out["layers.0.ffn.experts.0.w1.weight"]
    assert (
        weight.shape == (ROWS, COLS)
        and weight.dtype == torch.bfloat16
        and weight.is_meta
    )
    assert "layers.0.ffn.experts.0.w1.scale" not in out


def test_dequantizer_validate_reports_missing_and_residual_scales():
    tensors = _expert_tensors(seed=7)
    del tensors["layers.0.ffn.experts.0.w1.scale"]
    with pytest.raises(ValueError, match="Missing expected scale tensor"):
        MXFPDequantizer().validate(tensors)

    tensors = _expert_tensors(seed=8)
    orphan = {
        "layers.0.ffn.experts.0.w2.scale": tensors["layers.0.ffn.experts.0.w1.scale"]
    }
    with pytest.raises(ValueError, match="not consumed"):
        MXFPDequantizer().validate(orphan)


def test_dequantizer_declares_scale_dependency_and_clears_config():
    converter = MXFPDequantizer(targets=[r"re:.*experts.*"])
    assert converter.get_dependencies("layers.0.ffn.experts.0.w1.weight") == {
        "layers.0.ffn.experts.0.w1.scale"
    }
    assert converter.get_dependencies("layers.0.attn_norm.weight") == set()
    assert converter.update_config(object()) is None


def test_dequantizer_ignores_excluded_modules():
    converter = MXFPDequantizer(ignore=[r"re:.*engram.*"])
    tensors = {
        "layers.1.engram.wkv.weight": torch.randn(ROWS, COLS).to(torch.float8_e4m3fn),
        "layers.1.engram.wkv.scale": torch.full(
            (ROWS, COLS // GROUP), 127, dtype=torch.uint8
        ),
    }
    out = converter.process(tensors)
    assert out["layers.1.engram.wkv.weight"].dtype == torch.float8_e4m3fn
    assert "layers.1.engram.wkv.scale" in out


def test_decoded_mxfp4_requantizes_to_identical_codes_and_scales():
    """Decoding is exact, so RTN with the MXFP4 preset reproduces the source."""
    packed, scale = _packed_fp4(seed=9)
    decoded = dequantize_mxfp4_weight(packed, scale)
    scheme = preset_name_to_scheme("MXFP4", targets=["Linear"])
    scheme.format = "mxfp4-pack-quantized"
    module = initialize_quantized_linear(decoded, scheme, torch.device("cpu"))
    calibrate_weight(module)
    compress_module(module)
    state = module.state_dict()
    assert torch.equal(state["weight_scale"], scale)
    assert torch.equal(state["weight_packed"], _normalize_negative_zero(packed))
    requantized = dequantize_mxfp4_weight(state["weight_packed"], state["weight_scale"])
    assert torch.equal(requantized, decoded)
