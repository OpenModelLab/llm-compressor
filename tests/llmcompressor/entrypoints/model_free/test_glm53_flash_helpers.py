"""Shared tiny GLM fixtures and current recipe input/scope checks."""

import json
import re
from pathlib import Path

import pytest
import torch


def test_config_keeps_mlp_scope_and_excludes_unloaded_mtp(tmp_path):
    groups = configured_groups(tmp_path)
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
    from llmcompressor.datasets import calibration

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
    records = calibration.load_records(path, 1, 42)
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

    batch = next(iter(calibration.make_dataloader(records, Processor(), 8)))
    for key, value in tensors.items():
        assert batch[key] is value
    with pytest.raises(ValueError, match="exceeds"):
        next(iter(calibration.make_dataloader(records, Processor(), 7)))


@pytest.mark.parametrize("format", ["raw", "messages"])
def test_calibration_inputs_are_lazy_ordered_and_repeatable(tmp_path, format):
    import random

    from llmcompressor.datasets.calibration import calibration_dataloader

    texts = ["longer", "a", "tail"]
    path = tmp_path / "calibration.jsonl"
    if format == "raw":
        rows = texts
        expected = texts[:2]
    else:
        (tmp_path / "image.png").write_bytes(b"image-placeholder")
        rows = [
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": "image.png"},
                            {"type": "text", "text": text},
                        ],
                    }
                ]
            }
            for text in texts
        ]
        expected = texts.copy()
        random.Random(42).shuffle(expected)
        expected = expected[:2]
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    calls = []

    class Processor:
        def __call__(self, text, **kwargs):
            calls.append(text)
            return {"input_ids": torch.tensor([[ord(char) for char in text]])}

        def apply_chat_template(self, messages, **kwargs):
            assert kwargs["add_generation_prompt"] is False
            assert kwargs["truncation"] is False
            content = messages[0]["content"]
            assert Path(content[0]["image"]).is_absolute()
            return {
                **self(content[1]["text"]),
                "pixel_values": torch.ones(4, 48),
                "image_grid_thw": torch.tensor([[1, 2, 2]]),
            }

    loader = calibration_dataloader(path, Processor(), format=format, num_samples=2)
    assert calls == []
    for _ in range(2):
        batches = list(loader)
        assert [
            "".join(map(chr, batch["input_ids"][0].tolist())) for batch in batches
        ] == expected
    assert calls == expected * 2


@pytest.mark.parametrize("top_p,temperature", [(0.95, 1.0), (1.0, 1.0)])
def test_generation_config_guard_preserves_sampling_values_and_strict_reload(
    tmp_path, top_p, temperature
):
    from transformers import GenerationConfig

    generation = GenerationConfig(do_sample=False, top_p=top_p, temperature=temperature)
    from llmcompressor.modeling.glm5_next.model import prepare_generation_config

    prepare_generation_config(generation)
    generation.save_pretrained(tmp_path / "generation")
    restored = GenerationConfig.from_pretrained(tmp_path / "generation")
    restored.validate(strict=True)
    assert restored.do_sample is True
    assert restored.top_p == top_p and restored.temperature == temperature


def test_missing_expert_projection_fails_before_quantization(tmp_path):
    model = tiny_model(tmp_path)
    del model.model.language_model.layers[1].mlp.experts[1].up_proj
    with pytest.raises(ValueError, match="Incomplete MLP scope"):
        run_example(model, tiny_tokenizer(), phases=("quantization",))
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


def run_example(model, processor, loader=None, *, phases=None, step=3, output=None):
    """Run the actual example; stub loading only, optionally stop between stages."""
    import importlib
    from contextlib import nullcontext

    from llmcompressor.modeling.glm5_next.model import prepare_generation_config

    class StopAfterStages(Exception):
        pass

    scope = None
    with pytest.MonkeyPatch.context() as patch:
        folder = Path(__file__).resolve().parents[4] / "examples/quantization_w4a8_int8"
        patch.syspath_prepend(str(folder))
        example = importlib.import_module("glm53_flash_w4a8c8_quarot_flex_ssz_example")
        source = Path(model.config._name_or_path)
        destination = output or source.parent / "example-output"
        patch.setattr(example, "MODEL_ID", str(source))
        patch.setattr(example, "SAVE_DIR", str(destination))
        patch.setattr(example, "OFFLOAD_DIR", None)
        patch.setattr(example, "DEVICE", "cpu")
        patch.setattr(example, "STEP", step)
        patch.setattr(example, "load_context", lambda *a, **kw: nullcontext())
        patch.setattr(
            example.Glm53RecipeModel, "from_pretrained", lambda *a, **kw: model
        )
        patch.setattr(
            model,
            "prepare_calibration_weights",
            lambda: prepare_generation_config(model.generation_config),
            raising=False,
        )
        patch.setattr(
            example.AutoProcessor, "from_pretrained", lambda *a, **kw: processor
        )
        patch.setattr(example, "calibration_dataloader", lambda *a, **kw: loader)
        native_validate, native_oneshot = example.validate_source, example.oneshot

        def capture_scope(model, groups):
            nonlocal scope
            scope = native_validate(model, groups)
            return scope

        def execute(**kwargs):
            modifier = kwargs["recipe"]
            if isinstance(modifier, example.Glm53QuaRotModifier):
                stage = "quarot"
            elif isinstance(modifier, example.Glm53FlexSmoothModifier):
                stage = "flex_smooth"
            else:
                stage = "quantization"
            if phases is None or stage in phases:
                result = native_oneshot(**kwargs)
            else:
                result = model
            if output is None and (phases == () or stage == "quantization"):
                raise StopAfterStages
            return result

        patch.setattr(example, "validate_source", capture_scope)
        patch.setattr(example, "oneshot", execute)
        try:
            example.main()
        except StopAfterStages:
            pass
    return scope


def configured_groups(tmp_path):
    """Read the real example configuration without running a transform."""
    model = tiny_model(tmp_path / "config-source")
    return run_example(model, tiny_tokenizer(), phases=(), step=50)["config_groups"]
