import json
import os

import torch
import torch.nn as nn
from compressed_tensors.quantization import apply_quantization_config
from safetensors import safe_open
from transformers import PretrainedConfig, PreTrainedModel

from llmcompressor.modifiers.quantization.quantization import QuantizationModifier
from llmcompressor.transformers.compression.compressed_tensors_utils import (
    _encode_kv_cache_scales,
    modify_save_pretrained,
)


class _StubAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.k_proj = nn.Linear(16, 16, bias=False)
        self.v_proj = nn.Linear(16, 16, bias=False)

    def forward(self, x, past_key_values=None):
        return x


class _StubModel(PreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.layers = nn.ModuleList([_StubAttention() for _ in range(2)])

    def forward(self, x):
        return x


def _make_model(kv_scale_dtype):
    config = PretrainedConfig(num_attention_heads=2, num_key_value_heads=2, head_dim=8)
    model = _StubModel(config)
    modifier = QuantizationModifier(
        targets=["Linear"],
        kv_cache_scheme=dict(
            num_bits=8,
            type="float",
            strategy="channel",
            symmetric=True,
            scale_dtype=kv_scale_dtype,
        ),
    )
    apply_quantization_config(model, modifier.resolved_config)
    return model


def test_encode_kv_cache_scales_uint8():
    """Encoding maps power-of-2 float scales to E8M0 exponents (bias 127)."""
    model = _make_model(torch.uint8)

    with torch.no_grad():
        model.layers[0].v_scale.copy_(torch.full((16, 1), 0.125))  # 2 ** -3

    _encode_kv_cache_scales(model)

    for attn in model.layers:
        for name in ("k_scale", "v_scale"):
            scale = getattr(attn, name)
            assert scale.dtype == torch.uint8
            assert tuple(scale.shape) == (16, 1)

    # 127 + log2(2 ** -3) == 124
    assert torch.equal(
        model.layers[0].v_scale, torch.full((16, 1), 124, dtype=torch.uint8)
    )


def test_encode_kv_cache_scales_idempotent():
    """A second encoding pass leaves the already-encoded scales untouched."""
    model = _make_model(torch.uint8)
    _encode_kv_cache_scales(model)

    encoded = model.layers[0].v_scale.clone()
    _encode_kv_cache_scales(model)

    assert torch.equal(model.layers[0].v_scale, encoded)


def test_encode_kv_cache_scales_skips_non_uint8_scheme():
    """Schemes without uint8 scale_dtype are left as float."""
    model = _make_model(None)

    _encode_kv_cache_scales(model)

    for attn in model.layers:
        assert attn.v_scale.dtype.is_floating_point


def test_save_pretrained_writes_uint8_kv_cache_scales(tmp_path):
    """The save chain encodes k/v scales and records the kv_cache_scheme."""
    model = _make_model(torch.uint8)
    save_dir = str(tmp_path)

    modify_save_pretrained(model)
    model.save_pretrained(save_dir)

    with safe_open(os.path.join(save_dir, "model.safetensors"), framework="pt") as f:
        scale_dtypes = {
            key: f.get_slice(key).get_dtype()
            for key in f.keys()
            if key.endswith(("k_scale", "v_scale"))
        }

    assert len(scale_dtypes) == 4
    assert all(dtype == "U8" for dtype in scale_dtypes.values()), scale_dtypes

    with open(os.path.join(save_dir, "config.json")) as fh:
        saved_cfg = json.load(fh)

    kv_cache_scheme = saved_cfg["quantization_config"]["kv_cache_scheme"]
    assert kv_cache_scheme["strategy"] == "channel"
    assert kv_cache_scheme["symmetric"] is True
    assert kv_cache_scheme["scale_dtype"] in ("uint8", "torch.uint8")
