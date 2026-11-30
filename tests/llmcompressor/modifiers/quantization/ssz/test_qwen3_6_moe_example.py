"""Exercise SSZ on real, locally constructed Qwen MoE experts."""

import json
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest
import torch
from compressed_tensors.compressors import ModelCompressor
from compressed_tensors.compressors.pack_quantized.helpers import (
    unpack_from_int32,
)
from compressed_tensors.quantization import (
    apply_quantization_config,
)
from safetensors import safe_open
from safetensors.torch import load_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import (
    CompressedTensorsConfig,
    PreTrainedTokenizerFast,
    Qwen3_5MoeConfig,
    Qwen3_5MoeForConditionalGeneration,
)
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeRMSNorm

from llmcompressor import oneshot
from llmcompressor.modeling.moe.linearize import linearize_moe

pytestmark = pytest.mark.unit

EXAMPLE = (
    Path(__file__).resolve().parents[5]
    / "examples/quantization_w4a8_int8/qwen3_6_moe_ssz_example.py"
)


@lru_cache
def _load_example(path=EXAMPLE):
    spec = spec_from_file_location("ssz_moe_example", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("expert_format", ["pack-quantized", "int-quantized"])
def test_moe_checkpoint_and_reload(tmp_path, monkeypatch, expert_format):
    config = Qwen3_5MoeConfig(
        text_config=dict(
            vocab_size=32,
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            layer_types=["linear_attention", "full_attention"],
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            moe_intermediate_size=16,
            shared_expert_intermediate_size=16,
            num_experts=4,
            num_experts_per_tok=2,
            max_position_embeddings=32,
        ),
        vision_config=dict(
            depth=1,
            hidden_size=32,
            intermediate_size=64,
            num_heads=4,
            out_hidden_size=32,
            num_position_embeddings=16,
            patch_size=2,
        ),
    )
    torch.manual_seed(42)
    model = Qwen3_5MoeForConditionalGeneration(config).to(torch.bfloat16)
    for module in model.modules():
        if isinstance(module, Qwen3_5MoeRMSNorm):
            with torch.no_grad():
                module.weight.fill_(0.003)
    original = {
        name: value.detach().clone() for name, value in model.state_dict().items()
    }
    norms = {
        name + ".weight"
        for name, module in model.named_modules()
        if isinstance(module, Qwen3_5MoeRMSNorm)
    }
    source = tmp_path / "source"
    output = tmp_path / "quantized"
    model.save_pretrained(source)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]")),
        unk_token="[UNK]",
    )
    tokenizer.save_pretrained(source)

    example = _load_example()
    monkeypatch.setattr(example, "MODEL_ID", str(source))
    monkeypatch.setattr(example, "SAVE_DIR", str(output))
    monkeypatch.setattr(example, "STEP", 3)
    monkeypatch.setattr(example, "CALIBRATION_DEVICE", "cpu")
    monkeypatch.setattr(example, "CALIBRATION_BATCH_SIZE", 5)
    monkeypatch.setattr(example, "EXPERT_FORMAT", expert_format)
    monkeypatch.setattr(example, "find_spec", lambda name: None)
    monkeypatch.setattr(
        example.AutoProcessor, "from_pretrained", lambda *args, **kwargs: tokenizer
    )
    # A machine with an available accelerator must still honor explicit CPU
    # placement. An informational device message alone would not establish this.
    monkeypatch.setattr(
        example,
        "get_main_device",
        lambda: pytest.fail("Explicit CPU calibration must not auto-select a device"),
    )
    monkeypatch.setattr(
        "llmcompressor.pipelines.data_free.pipeline.get_main_device",
        lambda: torch.device("cpu"),
    )
    reference = Qwen3_5MoeForConditionalGeneration(config).to(torch.bfloat16)
    reference.load_state_dict(original, strict=True)
    reference.config._name_or_path = str(source)
    linearize_moe(reference).to(torch.bfloat16)
    oneshot(
        model=reference,
        processor=tokenizer,
        recipe=example.create_recipe(),
        pipeline="datafree",
    )
    ModelCompressor.from_pretrained_model(reference).compress_model(reference)
    reference_state = reference.state_dict()
    example.main()

    quant_config = json.loads((output / "config.json").read_text())[
        "quantization_config"
    ]
    packed_experts = expert_format == "pack-quantized"
    assert quant_config["format"] == (
        "mixed-precision" if packed_experts else "int-quantized"
    )
    assert quant_config["quantization_status"] == "compressed"
    groups = list(quant_config["config_groups"].values())
    assert {group["weights"]["num_bits"] for group in groups} == {4, 8}
    for group in groups:
        assert group["weights"]["strategy"] == "channel"
        assert group["weights"]["observer"] == "ssz"
        assert group["input_activations"]["num_bits"] == 8
        assert group["input_activations"]["strategy"] == "token"
        assert group["input_activations"]["dynamic"] is True

    dequantized_experts = {}
    with safe_open(output / "model.safetensors", framework="pt") as saved:
        keys = set(saved.keys())
        # Batching native events must preserve all quantized tensors exactly:
        # scales, INT4 packed codes/shape, and W8 integer weights.
        for name in keys:
            prefix = name.rsplit(".", 1)[0]
            if prefix + ".weight_scale" in keys:
                assert torch.equal(saved.get_tensor(name), reference_state[name]), name
        weight_suffix = ".weight_packed" if packed_experts else ".weight"
        expert_weights = sorted(
            key
            for key in keys
            if ".mlp.experts." in key and key.endswith(weight_suffix)
        )
        # All experts are quantized without routing/calibration data, not only top-k.
        assert len(expert_weights) == 2 * 4 * 3
        for name in expert_weights:
            prefix = name.removesuffix(weight_suffix)
            if packed_experts:
                packed = saved.get_tensor(name)
                shape = saved.get_tensor(prefix + ".weight_shape").tolist()
                assert packed.dtype == torch.int32
                codes = unpack_from_int32(packed, 4, shape)
                assert packed.nbytes == codes.numel() // 2
            else:
                codes = saved.get_tensor(name)
            scale = saved.get_tensor(prefix + ".weight_scale")
            assert codes.dtype == torch.int8
            assert codes.min() >= -8 and codes.max() <= 7
            assert scale.dtype == torch.bfloat16
            assert scale.shape == (codes.shape[0], 1)
            assert torch.isfinite(scale).all() and (scale > 0).all()
            dequantized_experts[prefix + ".weight"] = codes.to(scale.dtype) * scale
        for name, value in original.items():
            if (
                name.startswith("model.visual.")
                or name in norms
                or ".mlp.gate." in name
                or ".shared_expert_gate." in name
                or ".linear_attn.in_proj_a." in name
                or ".linear_attn.in_proj_b." in name
                or ".linear_attn.out_proj." in name
                or name.endswith("embed_tokens.weight")
                or name == "lm_head.weight"
            ):
                assert torch.equal(saved.get_tensor(name), value), name
        for suffix in (
            "0.linear_attn.in_proj_qkv",
            "0.linear_attn.in_proj_z",
            "1.self_attn.q_proj",
            "1.self_attn.o_proj",
            "0.mlp.shared_expert.gate_proj",
        ):
            prefix = "model.language_model.layers." + suffix
            assert saved.get_tensor(prefix + ".weight").dtype == torch.int8
            assert prefix + ".weight_scale" in keys
        assert all(
            ".mlp.experts." in key for key in keys if key.endswith("weight_packed")
        )
        assert not any(key.endswith("input_scale") for key in keys)

    # Reload through the native CT layout into a fresh linearized model. HF's
    # default fused-expert converter assumes packed non-FP8 weights, whereas the
    # target Ascend loader consumes per-expert, unpacked INT4 codes.
    reloaded = Qwen3_5MoeForConditionalGeneration(config).to(torch.bfloat16)
    linearize_moe(reloaded).to(torch.bfloat16)
    compressor = ModelCompressor.from_compression_config(
        CompressedTensorsConfig(**quant_config)
    )
    apply_quantization_config(
        reloaded, compressor.quantization_config, run_compressed=False
    )
    compressor.compress_model(reloaded)
    reloaded.load_state_dict(load_file(output / "model.safetensors"), strict=True)
    compressor.decompress_model(reloaded)
    state = reloaded.state_dict()
    for name, expected in dequantized_experts.items():
        assert torch.equal(state[name], expected), name
    for name in norms:
        assert torch.equal(state[name], original[name]), name


def test_rejects_overwriting_source(monkeypatch):
    example = _load_example()
    monkeypatch.setattr(example, "SAVE_DIR", example.MODEL_ID)
    with pytest.raises(ValueError, match="must differ"):
        example.main()


def test_rejects_unknown_storage_before_loading(monkeypatch):
    example = _load_example()
    monkeypatch.setattr(example, "EXPERT_FORMAT", "packed")
    with pytest.raises(ValueError, match="EXPERT_FORMAT"):
        example.main()


def test_cpu_pipeline_receives_cpu_weights(monkeypatch):
    example = _load_example()
    monkeypatch.setattr(example, "CALIBRATION_DEVICE", "cpu")
    monkeypatch.setattr(example, "CALIBRATION_BATCH_SIZE", 1)
    model = torch.nn.Linear(19, 7, bias=False).to(torch.bfloat16)
    model.weight_observer = torch.nn.Identity()
    observed_devices = []
    monkeypatch.setattr(example.LifecycleCallbacks, "calibration_start", lambda: None)
    monkeypatch.setattr(example.LifecycleCallbacks, "calibration_end", lambda: None)
    monkeypatch.setattr(
        example.LifecycleCallbacks,
        "sequential_epoch_end",
        lambda modules: observed_devices.extend(m.weight.device for m in modules),
    )
    example.SSZDataFreePipeline()(model, None, None)
    assert observed_devices == [torch.device("cpu")]


def test_explicit_device_and_auto_selection(monkeypatch):
    example = _load_example()
    monkeypatch.setattr(example, "get_main_device", lambda: torch.device("cuda:0"))
    monkeypatch.setattr(example, "CALIBRATION_DEVICE", "cpu")
    assert example.get_calibration_device() == torch.device("cpu")
    monkeypatch.setattr(example, "CALIBRATION_DEVICE", "auto")
    assert example.get_calibration_device() == torch.device("cuda:0")
