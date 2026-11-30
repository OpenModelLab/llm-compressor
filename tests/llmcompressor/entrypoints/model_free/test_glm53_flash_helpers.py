"""Shared tiny GLM fixtures and current recipe input/scope checks."""

import importlib.util
import json
import re
from pathlib import Path

import pytest
import torch


@pytest.fixture(autouse=True)
def example_path(monkeypatch):
    folder = Path(__file__).resolve().parents[4] / "examples/quantization_w4a8_int8"
    monkeypatch.syspath_prepend(str(folder))


def example_module():
    path = Path(__file__).resolve().parents[4] / (
        "examples/quantization_w4a8_int8/glm53_flash_w4a8c8_quarot_flex_ssz_example.py"
    )
    spec = importlib.util.spec_from_file_location("glm_recipe_example", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_config_keeps_mlp_scope_and_excludes_unloaded_mtp():
    from glm53_flash_quantization import make_config_groups

    groups = make_config_groups(2)
    for group in groups.values():
        assert group["weights"]["strategy"] == "channel"
        assert group["weights"]["actorder"] is None
        assert group["input_activations"]["strategy"] == "token"
        assert group["input_activations"]["dynamic"] is True
    patterns = [p[3:] for group in groups.values() for p in group["targets"]]
    for namespace in ("model.language_model",):
        for suffix in ("gate_proj", "experts.0.up_proj", "shared_experts.down_proj"):
            name = f"{namespace}.layers.1.mlp.{suffix}"
            assert sum(bool(re.fullmatch(p, name)) for p in patterns) == 1
    for suffix in ("self_attn.q_proj", "mlp.gate", "hc_attn_fn"):
        name = f"model.language_model.layers.1.{suffix}"
        assert not any(re.fullmatch(p, name) for p in patterns)
    for name in (
        "model.language_model.layers.2.mlp.experts.0.up_proj",
        "mtp.layers.0.mlp.experts.0.up_proj",
    ):
        assert not any(re.fullmatch(p, name) for p in patterns)


def test_calibration_loader_keeps_processor_tensor_layout(tmp_path):
    example = example_module()
    (tmp_path / "image.png").write_bytes(b"test-image-placeholder")
    path = tmp_path / "calibration.jsonl"
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": "image.png"},
                {"type": "text", "text": "Describe it"},
            ],
        }
    ]
    path.write_text(json.dumps({"messages": messages}), encoding="utf-8")
    records = example.load_records(path, 1, 42)
    assert Path(records[0][0][0]["content"][0]["image"]).is_absolute()
    tensors = dict(
        input_ids=torch.ones(1, 8, dtype=torch.long),
        attention_mask=torch.ones(1, 8),
        pixel_values=torch.ones(4, 48),
        image_grid_thw=torch.tensor([[1, 2, 2]]),
    )

    class Processor:
        def apply_chat_template(self, _messages, **kwargs):
            assert kwargs["truncation"] is False
            assert kwargs["return_tensors"] == "pt"
            return tensors

    batch = next(iter(example.make_dataloader(records, Processor(), 8)))
    for key, value in tensors.items():
        assert batch[key] is value
    with pytest.raises(ValueError, match="exceeds"):
        next(iter(example.make_dataloader(records, Processor(), 7)))


@pytest.mark.parametrize("top_p,temperature", [(0.95, 1.0), (1.0, 1.0)])
def test_generation_config_guard_preserves_sampling_values_and_strict_reload(
    tmp_path, top_p, temperature
):
    from transformers import GenerationConfig

    generation = GenerationConfig(do_sample=False, top_p=top_p, temperature=temperature)
    example_module().prepare_generation_config(generation)
    generation.save_pretrained(tmp_path / "generation")
    restored = GenerationConfig.from_pretrained(tmp_path / "generation")
    restored.validate(strict=True)
    assert restored.do_sample is True
    assert restored.top_p == top_p and restored.temperature == temperature


def test_missing_expert_projection_fails_before_quantization(tmp_path):
    model = tiny_model(tmp_path)
    del model.model.language_model.layers[1].mlp.experts[1].up_proj
    with pytest.raises(ValueError, match="Incomplete MLP scope"):
        example_module().quantize_mlp(
            model, tiny_tokenizer(), step=3, strict_recipe=True
        )
    assert all(
        getattr(module, "quantization_scheme", None) is None
        for module in model.modules()
    )


def tiny_model(tmp_path):
    from transformers import Glm5NextConfig, Glm5NextForConditionalGeneration

    torch.manual_seed(43)
    config = Glm5NextConfig(
        text_config=dict(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            moe_intermediate_size=16,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            n_routed_experts=2,
            num_experts_per_tok=1,
            n_shared_experts=1,
            n_group=1,
            topk_group=1,
            q_lora_rank=16,
            kv_lora_rank=16,
            qk_nope_head_dim=16,
            qk_rope_head_dim=0,
            v_head_dim=16,
            index_n_heads=2,
            index_head_dim=8,
            index_topk=4,
            index_kpool=2,
            layer_types=["linear_attention", "indexed_attention"],
            linear_head_dim=16,
            linear_num_heads=2,
            linear_conv_kernel_dim=2,
            mlp_layer_types=["dense", "sparse"],
            indexer_types=["full"] * 2,
            hc_mult=2,
            hc_sinkhorn_iters=2,
            pad_token_id=0,
            use_cache=False,
        ),
        vision_config=dict(
            depth=1,
            hidden_size=32,
            num_heads=2,
            intermediate_size=64,
            out_hidden_size=32,
            projection_intermediate_size=64,
            patch_size=4,
            spatial_merge_size=1,
            temporal_patch_size=1,
        ),
        image_token_id=60,
        image_start_token_id=61,
        image_end_token_id=62,
        video_token_id=63,
    )
    source = tmp_path / "source"
    Glm5NextForConditionalGeneration(config).save_pretrained(source)
    from llmcompressor.modeling.moe.linearize import linearize_moe

    return linearize_moe(
        Glm5NextForConditionalGeneration.from_pretrained(source, dtype=torch.float32)
    )


def tiny_tokenizer():
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    return PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]")),
        unk_token="[UNK]",
        pad_token="[UNK]",
    )


def tiny_batches():
    generator = torch.Generator().manual_seed(44)
    batch = dict(
        input_ids=torch.tensor([[61, 60, 60, 60, 60, 62, 4, 5]]),
        attention_mask=torch.ones(1, 8, dtype=torch.long),
        pixel_values=torch.randn(4, 48, generator=generator),
        image_grid_thw=torch.tensor([[1, 2, 2]]),
        mm_token_type_ids=torch.tensor([[0, 1, 1, 1, 1, 0, 0, 0]]),
    )
    return torch.utils.data.DataLoader([batch], batch_size=None)
