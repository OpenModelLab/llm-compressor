"""Numerical and real-lifecycle checks for the framework GLM53 adapters."""

import importlib.util
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from tests.llmcompressor.entrypoints.model_free.test_glm53_flash_helpers import (
    run_example,
)


@pytest.mark.usefixtures("setup_modifier_factory")
@pytest.mark.parametrize(
    "name,package",
    [
        ("Glm53QuaRotModifier", "quarot"),
        ("Glm53FlexSmoothModifier", "flex_smooth"),
    ],
)
def test_glm_modifiers_are_discoverable_in_algorithm_packages(name, package):
    from llmcompressor.recipe import Recipe

    recipe = Recipe.from_dict({"quant_stage": {"transform_modifiers": {name: {}}}})
    restored = Recipe.from_dict(recipe.to_dict()).modifiers[0]
    assert type(restored).__name__ == name
    assert type(restored).__module__ == (
        f"llmcompressor.modifiers.transform.{package}.glm5_next"
    )


@pytest.fixture
def example_modules(monkeypatch):
    folder = Path(__file__).resolve().parents[4] / "examples/quantization_w4a8_int8"
    monkeypatch.syspath_prepend(str(folder))
    import glm53_flash_w4a8c8_quarot_flex_ssz_example as example

    from llmcompressor.modifiers.transform.quarot import glm5_next as preprocessing

    return preprocessing, example


def tiny_glm(tmp_path, *, with_mtp=False, all_sparse=False):
    from transformers import Glm5NextForConditionalGeneration

    from llmcompressor.modeling.moe.linearize import linearize_moe

    path = Path(__file__).with_name("test_glm53_flash_helpers.py")
    spec = importlib.util.spec_from_file_location("glm_preprocess_fixtures", path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    old = helper.tiny_model(tmp_path)
    config = old.config
    config.text_config.q_lora_rank = 32  # native shifted Hadamard has 32-wide blocks
    config.text_config.index_topk = 16
    config.text_config.index_kpool_compress = True
    config.text_config.num_nextn_predict_layers = int(with_mtp)
    if all_sparse:
        config.text_config.mlp_layer_types = [
            "sparse"
        ] * config.text_config.num_hidden_layers
    if with_mtp:
        from llmcompressor.modeling.glm5_next.model import Glm53RecipeModel

        model = Glm53RecipeModel(config)
    else:
        model = Glm5NextForConditionalGeneration(config)
    model = linearize_moe(model.float()).eval()
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if parameter.ndim == 1 and name.endswith("norm.weight"):
                parameter.uniform_(0.5, 1.5)
    return model, helper


def test_rotated_text_and_image_logits_and_float_reload(tmp_path, example_modules):
    from transformers import Glm5NextForConditionalGeneration

    from llmcompressor import oneshot

    preprocessing, _ = example_modules
    model, helper = tiny_glm(tmp_path)
    text = dict(input_ids=torch.tensor([[4, 5, 6, 7]]), attention_mask=torch.ones(1, 4))
    image = next(iter(helper.tiny_batches()))
    with torch.no_grad():
        expected = [model(**batch).logits.clone() for batch in (text, image)]
    bare_keys = {
        name
        for name, _ in model.named_parameters()
        if name.endswith((".fn", "compress_gate"))
    }
    gate_before = model.model.language_model.layers[
        1
    ].self_attn.indexer.index_kpool_compress_gate.clone()
    modifier = preprocessing.Glm53QuaRotModifier()
    oneshot(
        model=model,
        processor=helper.tiny_tokenizer(),
        recipe=modifier,
        pipeline="datafree",
        tie_word_embeddings=False,
    )
    assert model.config.quarot_config["status"] == "applied"
    assert bare_keys <= set(dict(model.named_parameters()))
    assert not torch.equal(
        gate_before,
        model.model.language_model.layers[
            1
        ].self_attn.indexer.index_kpool_compress_gate,
    )
    with torch.no_grad():
        for batch, reference in zip((text, image), expected):
            torch.testing.assert_close(
                model(**batch).logits, reference, rtol=5e-4, atol=5e-5
            )
    output = tmp_path / "rotated-float"
    model.save_pretrained(output)
    restored = Glm5NextForConditionalGeneration.from_pretrained(output).eval()
    with torch.no_grad():
        for batch, reference in zip((text, image), expected):
            torch.testing.assert_close(
                restored(**batch).logits, reference, rtol=5e-4, atol=5e-5
            )


def test_real_quarot_flex_ssz_lifecycles_and_ct_export(
    tmp_path, example_modules, monkeypatch
):
    preprocessing, example = example_modules

    model, helper = tiny_glm(tmp_path)
    batch = next(iter(helper.tiny_batches()))
    with torch.no_grad():
        reference = model(**batch).logits.clone()
    searches = []
    from llmcompressor.modifiers.transform.flex_smooth import glm5_next as smoothing

    native_search = smoothing.search_alpha_beta

    def record_search(activation, weight):
        result = native_search(activation, weight)
        searches.append((activation.shape[0], result))
        return result

    monkeypatch.setattr(smoothing, "search_alpha_beta", record_search)
    run_example(
        model,
        helper.tiny_tokenizer(),
        helper.tiny_batches(),
        phases=("quarot", "flex_smooth"),
    )
    assert len(searches) == 3  # KDA input, DSA input, DSA q_a norm
    assert all(tokens == 8 for tokens, _ in searches)
    assert all(
        len(result.alpha_losses) == len(result.beta_losses) == 21
        for _, result in searches
    )
    assert model.config.flex_smooth_config["status"] == "applied"
    assert not any(module._forward_pre_hooks for module in model.modules())
    with torch.no_grad():
        torch.testing.assert_close(
            model(**batch).logits, reference, rtol=8e-4, atol=8e-5
        )
    output = tmp_path / "ct"
    run_example(
        model,
        helper.tiny_tokenizer(),
        phases=("quantization",),
        output=output,
    )
    from llmcompressor.modeling.glm5_next.export import audit_config

    audit = audit_config(output)
    assert audit["projections"] == dict(dense=3, routed=6, shared=3)
    tensors = {}
    for shard in output.glob("model*.safetensors"):
        tensors.update(load_file(shard))
    assert sum(name.endswith("weight_packed") for name in tensors) == 6
    assert sum(value.dtype == torch.int8 for value in tensors.values()) == 6
    assert any(name.endswith("index_kpool_compress_gate") for name in tensors)
    assert not any(
        name.endswith("index_kpool_compress_gate.weight") for name in tensors
    )


def test_framework_recipe_runs_image_mtp_and_saves_serving_metadata(tmp_path):
    from transformers import GenerationConfig

    from llmcompressor.modeling.glm5_next.export import audit_config

    model, helper = tiny_glm(tmp_path, with_mtp=True)
    model.generation_config.do_sample = False
    model.generation_config.top_p = 0.95
    model.generation_config.temperature = 1.0
    output = tmp_path / "recipe-ct"
    run_example(model, helper.tiny_tokenizer(), helper.tiny_batches(), output=output)
    config = json.loads((output / "config.json").read_text())
    assert config["architectures"] == ["Glm5NextForConditionalGeneration"]
    assert config["quarot_config"]["status"] == "applied"
    assert config["flex_smooth_config"]["status"] == "applied"
    quantization = config["quantization_config"]
    assert set(quantization["config_groups"]) == {"dense", "routed", "shared"}
    assert quantization["is_rot_used"] is True
    assert audit_config(output)["projections"] == dict(dense=3, routed=12, shared=6)
    tensors = {}
    for shard in output.glob("model*.safetensors"):
        tensors.update(load_file(shard))
    assert tensors["rot.weight"].shape == (32, 32)
    assert not any(name.startswith("mtp.") for name in tensors)
    generation = GenerationConfig.from_pretrained(output)
    generation.validate(strict=True)
    assert generation.do_sample and generation.top_p == 0.95


def test_bf16_smoothing_keeps_observed_outputs_for_downstream_statistics(
    tmp_path, example_modules, monkeypatch
):
    preprocessing, example = example_modules
    model, helper = tiny_glm(tmp_path)
    model.bfloat16()
    control, _ = tiny_glm(tmp_path / "control")
    control.bfloat16().load_state_dict(model.state_dict())
    expected = {}
    captured = {}
    original = example.Glm53FlexSmoothModifier

    class ObserveOnly(original):
        def _smooth(self, model, item):
            expected[item.source] = torch.cat(self._cache[item.source]).clone()
            self._processed.add(item.source)
            self._cache.pop(item.source)

    monkeypatch.setattr(example, "Glm53FlexSmoothModifier", ObserveOnly)
    run_example(
        control,
        helper.tiny_tokenizer(),
        helper.tiny_batches(),
        phases=("quarot", "flex_smooth"),
    )

    class InspectSmooth(original):
        def _smooth(self, model, item):
            captured[item.source] = torch.cat(self._cache[item.source]).clone()
            super()._smooth(model, item)

    monkeypatch.setattr(example, "Glm53FlexSmoothModifier", InspectSmooth)
    run_example(
        model,
        helper.tiny_tokenizer(),
        helper.tiny_batches(),
        phases=("quarot", "flex_smooth"),
    )
    actual = captured["model.language_model.layers.1.input_layernorm"]
    torch.testing.assert_close(
        actual,
        expected["model.language_model.layers.1.input_layernorm"],
        rtol=0,
        atol=0,
    )


def test_missing_mtp_weights_are_rejected_before_transform(tmp_path, example_modules):
    preprocessing, example = example_modules
    model, _ = tiny_glm(tmp_path)
    model.config.text_config.num_nextn_predict_layers = 1
    original = model.model.language_model.embed_tokens.weight.clone()
    from llmcompressor.modeling.glm5_next.transforms import build_glm53_plans

    with pytest.raises(ValueError, match="Unexpected decoder count"):
        build_glm53_plans(model)
    torch.testing.assert_close(
        model.model.language_model.embed_tokens.weight, original, rtol=0, atol=0
    )


def test_raw_calibration_preserves_order_and_rejects_messages(
    tmp_path, example_modules
):
    from llmcompressor.datasets import calibration as example

    path = tmp_path / "mix.jsonl"
    path.write_text('"second"\n"first"\n')
    assert example.read_raw_calibration(path) == ["second", "first"]
    path.write_text('{"messages": []}\n')
    with pytest.raises(ValueError, match="JSON strings"):
        example.read_raw_calibration(path)


@pytest.mark.parametrize(
    "calibration_format,with_mtp",
    [("raw", False), ("messages", False), ("raw", True), ("messages", True)],
)
def test_example_exports_quantized_model(
    tmp_path, example_modules, monkeypatch, calibration_format, with_mtp
):
    if importlib.util.find_spec("torchvision") is None:
        pytest.skip("Native Transformers patch loader requires torchvision")

    import glm53_flash_w4a8c8_quarot_flex_ssz_example as example
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import AutoProcessor, GenerationConfig, PreTrainedTokenizerFast

    model, helper = tiny_glm(tmp_path, with_mtp=with_mtp)
    source, output = tmp_path / "cli-source", tmp_path / "cli-output"
    model.save_pretrained(source)
    (source / "generation_config.json").write_text(
        json.dumps(dict(do_sample=False, top_p=0.95, temperature=1.0))
    )
    calibration = tmp_path / "mix.jsonl"
    calibration.write_text('"one two three four"\n')
    backend = Tokenizer(
        WordLevel(
            {"[UNK]": 0, "one": 4, "two": 5, "three": 6, "four": 7}, unk_token="[UNK]"
        )
    )
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", pad_token="[UNK]"
    )
    processor = tokenizer
    if calibration_format == "messages":
        import struct
        import zlib

        image = tmp_path / "calib.png"

        def png_chunk(tag, data):
            return (
                struct.pack(">I", len(data))
                + tag
                + data
                + struct.pack(">I", zlib.crc32(tag + data))
            )

        image.write_bytes(
            b"\x89PNG\r\n\x1a\n"
            + png_chunk(b"IHDR", struct.pack(">IIBBBBB", 8, 8, 8, 2, 0, 0, 0))
            + png_chunk(
                b"IDAT", zlib.compress((b"\x00" + bytes([120, 60, 40]) * 8) * 8)
            )
            + png_chunk(b"IEND", b"")
        )
        calibration.write_text(
            json.dumps(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image", "image": image.name},
                                {"type": "text", "text": "Describe this image"},
                            ],
                        }
                    ]
                }
            )
        )

        class ImageProcessor:
            def apply_chat_template(self, messages, **kwargs):
                assert Path(messages[0]["content"][0]["image"]).is_file()
                assert kwargs["truncation"] is False
                return next(iter(helper.tiny_batches()))

            def save_pretrained(self, output):
                tokenizer.save_pretrained(output)

        processor = ImageProcessor()
    monkeypatch.setattr(AutoProcessor, "from_pretrained", lambda *a, **kw: processor)
    for name, value in dict(
        MODEL_ID=str(source),
        SAVE_DIR=str(output),
        OFFLOAD_DIR=None,
        CALIBRATION_FILE=str(calibration),
        CALIBRATION_FORMAT=calibration_format,
        NUM_CALIBRATION_SAMPLES=1,
        DEVICE="cpu",
        STEP=3,
    ).items():
        monkeypatch.setattr(example, name, value)
    example.main()
    assert not (output / "calibration_report.json").exists()
    assert not (output / "glm53_rotation.safetensors").exists()
    assert not (output / "glm53_flex_scales.safetensors").exists()
    config = json.loads((output / "config.json").read_text())
    assert config["quarot_config"]["status"] == "applied"
    assert config["flex_smooth_config"]["status"] == "applied"
    assert not config["flex_smooth_config"]["results"]
    assert config["architectures"] == ["Glm5NextForConditionalGeneration"]
    if with_mtp:
        payload = {}
        for shard in output.glob("model*.safetensors"):
            payload.update(load_file(shard))
        prefix = "model.language_model.layers.2"
        assert f"{prefix}.mlp.experts.0.up_proj.weight_packed" in payload
        assert (
            payload[f"{prefix}.mlp.shared_experts.down_proj.weight"].dtype == torch.int8
        )
        assert f"{prefix}.mlp.experts.0.up_proj.weight" not in payload
        assert payload["rot.weight"].shape == (32, 32)
        config = json.loads((output / "config.json").read_text())
        assert config["quantization_config"]["is_rot_used"] is True
        from llmcompressor.modeling.glm5_next.export import _matches

        assert _matches(
            "model.layers.2.mlp.experts.0.up_proj",
            config["quantization_config"]["config_groups"]["routed"]["targets"],
        )
        assert json.loads((output / "config.json").read_text())["architectures"] == [
            "Glm5NextForConditionalGeneration"
        ]
    from llmcompressor.modeling.glm5_next.export import audit_config

    assert audit_config(output)["projections"] == dict(
        dense=3, routed=12 if with_mtp else 6, shared=6 if with_mtp else 3
    )
    assert GenerationConfig.from_pretrained(output).do_sample is True
    assert (
        json.loads((source / "generation_config.json").read_text())["do_sample"]
        is False
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_weight_qparams_codes_survive_native_ct_export(
    tmp_path, example_modules, dtype
):
    from compressed_tensors.compressors.pack_quantized.helpers import unpack_from_int32

    from llmcompressor.modifiers.quantization.ssz.observer import weight_qparams

    _, example = example_modules
    model, helper = tiny_glm(tmp_path)
    model.to(dtype)
    run_example(
        model,
        helper.tiny_tokenizer(),
        helper.tiny_batches(),
        phases=("quarot", "flex_smooth"),
    )
    expected = {}
    for name, module in model.named_modules():
        if (
            name.startswith("model.language_model.layers.")
            and ".mlp." in name
            and name.endswith(("gate_proj", "up_proj", "down_proj"))
        ):
            bits, method = (4, "ssz") if ".experts." in name else (8, "minmax")
            expected[name] = weight_qparams(module.weight, bits, method, step=3)
    output = tmp_path / "reference-ct"
    run_example(
        model,
        helper.tiny_tokenizer(),
        phases=("quantization",),
        output=output,
    )
    payload = {}
    for shard in output.glob("model*.safetensors"):
        payload.update(load_file(shard))
    for name, (scale, codes) in expected.items():
        torch.testing.assert_close(
            payload[f"{name}.weight_scale"], scale, rtol=0, atol=0
        )
        if ".experts." in name:
            shape = torch.Size(payload[f"{name}.weight_shape"].tolist())
            actual = unpack_from_int32(payload[f"{name}.weight_packed"], 4, shape)
        else:
            actual = payload[f"{name}.weight"]
        torch.testing.assert_close(actual, codes, rtol=0, atol=0)


@pytest.mark.parametrize(
    "dtype,with_mtp,all_sparse",
    [
        (torch.float32, False, False),
        (torch.bfloat16, False, False),
        (torch.float32, True, False),
        (torch.bfloat16, True, False),
        (torch.bfloat16, True, True),
    ],
)
def test_combined_quantization_matches_separate_calls(
    tmp_path, dtype, with_mtp, all_sparse
):
    from copy import deepcopy

    from llmcompressor import oneshot
    from llmcompressor.modeling.glm5_next.export import finalize_export
    from llmcompressor.modifiers.quantization import QuantizationModifier

    model, helper = tiny_glm(
        tmp_path / "combined-source", with_mtp=with_mtp, all_sparse=all_sparse
    )
    model.to(dtype)
    processor = helper.tiny_tokenizer()
    scope = run_example(
        model, processor, helper.tiny_batches(), phases=("quarot", "flex_smooth")
    )
    reference, _ = tiny_glm(
        tmp_path / "separate-source", with_mtp=with_mtp, all_sparse=all_sparse
    )
    reference.to(dtype)
    if hasattr(model, "rot"):
        reference.rot = torch.nn.Linear(
            model.rot.in_features, model.rot.out_features, bias=False, dtype=dtype
        )
    reference.load_state_dict(model.state_dict())
    reference.generation_config = deepcopy(model.generation_config)
    reference.config.quarot_config = deepcopy(model.config.quarot_config)
    reference.config.flex_smooth_config = deepcopy(model.config.flex_smooth_config)

    # Reference: the previous three independent weight-quantization lifecycles.
    for family in ("dense", "routed", "shared"):
        if scope["projection_counts"][family]:
            oneshot(
                model=reference,
                processor=processor,
                recipe=QuantizationModifier(
                    config_groups={family: deepcopy(scope["config_groups"][family])}
                ),
                pipeline="datafree",
                tie_word_embeddings=False,
            )
    reference_output = tmp_path / "separate"
    reference.save_pretrained(reference_output, save_compressed=True)
    finalize_export(reference_output, scope)

    combined_output = tmp_path / "combined"
    run_example(model, processor, phases=("quantization",), output=combined_output)
    separate, combined = {}, {}
    for folder, payload in ((reference_output, separate), (combined_output, combined)):
        for shard in folder.glob("model*.safetensors"):
            payload.update(load_file(shard))
    assert separate.keys() == combined.keys()
    for name, expected in separate.items():
        assert expected.dtype == combined[name].dtype, name
        torch.testing.assert_close(combined[name], expected, rtol=0, atol=0, msg=name)
    before = json.loads((reference_output / "config.json").read_text())
    after = json.loads((combined_output / "config.json").read_text())
    assert after["quantization_config"] == before["quantization_config"]
