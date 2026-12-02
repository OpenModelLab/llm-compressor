"""End-to-end scope tests for the GLM-5.3-Flash W4A4 recipe on a real model.

Unlike ``test_glm53_flash_w4a4c4_scope.py`` (synthetic module tree), these
tests build a tiny GLM-5.3-Flash with the real Transformers classes and the
release layout -- 45 backbone layers (L0-L44), DSA every 4th layer from L3
through L43, L0-L2 dense, and the MTP draft as layer 45 (DSA + MoE, the layout
transformers registers under ``layers\\.45\\.``) -- load it through llm-compressor's real
``load_context`` (MTP adapter + MoE linearization), and check the recipe on the
resulting *real* module names:

  * the quantized set equals the intended W4A4 scope;
  * the data-free pipeline quantizes every targeted module with the intended
    observers (including the MTP draft) and leaves everything else BF16;
  * the compressed checkpoint round-trips through compressed-tensors.

Requires Transformers with ``glm5_next``; skipped otherwise.
"""

import fnmatch
import json
import os
import re
from collections import Counter, OrderedDict
from copy import deepcopy

import pytest
import torch
from compressed_tensors.utils.match import match_named_modules

from llmcompressor.modifiers.transform.utils.hybrid_attention import (
    get_config_layer_types,
)

from .test_glm53_flash_w4a4c4_scope import _load_recipe_builder

try:
    from transformers import Glm5NextForConditionalGeneration
    from transformers.models.glm5_next.configuration_glm5_next import (
        Glm5NextConfig,
        Glm5NextTextConfig,
    )

    HAS_GLM5_NEXT = True
except ImportError:  # pragma: no cover - depends on the Transformers version
    HAS_GLM5_NEXT = False

pytestmark = pytest.mark.skipif(
    not HAS_GLM5_NEXT, reason="Transformers without glm5_next"
)

N_LAYERS = 45  # backbone layers; the MTP draft is layer 45 (= N_LAYERS)
DSA_LAYERS = frozenset(range(3, N_LAYERS, 4))  # 3, 7, ..., 43
MTP_LAYER = N_LAYERS  # 45
DENSE_LAYERS = 3
N_EXPERTS = 4

_GROUP_TO_QUANT_TYPE = {
    "routed_experts": "W4A4",
    "dsa_attention": "W8A8",
    "shared_and_dense_mlp": "W8A8",
}


def _tiny_config() -> Glm5NextConfig:
    text = Glm5NextTextConfig(
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        n_routed_experts=N_EXPERTS,
        num_experts_per_tok=2,
        n_shared_experts=1,
        num_hidden_layers=N_LAYERS,
        layer_types=[
            "indexed_attention" if i in DSA_LAYERS else "linear_attention"
            for i in range(N_LAYERS)
        ],
        mlp_layer_types=["dense" if i < DENSE_LAYERS else "sparse" for i in range(N_LAYERS)],
        indexer_types=["full"] * N_LAYERS,
        num_nextn_predict_layers=1,
        num_mtp_layers=1,
        vocab_size=512,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        linear_num_heads=4,
        linear_head_dim=16,
        num_attention_heads=4,
        num_key_value_heads=4,
        q_lora_rank=32,
        kv_lora_rank=32,
        qk_rope_head_dim=0,
        qk_nope_head_dim=16,
        v_head_dim=16,
        index_head_dim=16,
        index_n_heads=2,
        index_topk=4,
        index_kpool=4,
        hc_mult=1,
    )
    return Glm5NextConfig(text_config=text)


def _init_weights(module: torch.nn.Module) -> None:
    for p in module.parameters():
        if p.dtype.is_floating_point:
            with torch.no_grad():
                p.normal_(0, 0.02)


def _write_mtp_checkpoint(source: str, model, backbone: torch.nn.Module) -> None:
    """Append the MTP draft under the *released checkpoint's* key layout.

    Verified against the real GLM-5.3-Flash checkpoint (``layers.45`` holds 1760
    tensors): the draft is the layer after the backbone under the VLM prefix
    with **no ``mtp_block`` segment**, its experts are stored **per-expert 2D**
    (``mlp.experts.N.{gate,up,down}_proj``), exactly like the backbone, and
    the head siblings are flat (``enorm`` / ``hnorm`` / ``eh_proj`` /
    ``shared_head.norm``). The adapter's conversions map this layout onto the
    draft module tree (``layers.0.mtp_block.*`` + ``layers.0.{enorm,...}``).
    """
    from safetensors.torch import load_file, save_file

    from llmcompressor.modeling.moe.linearize import linearize_moe
    from llmcompressor.transformers.compression.mtp_compat import (
        get_mtp_config,
    )
    from llmcompressor.transformers.compression.mtp_compat.glm5_next_for_conditional_generation import (
        Glm5NextMtpModel,
    )

    # Build the draft exactly like load_mtp_model does (temporary config alias).
    from compressed_tensors.utils import patch_attr

    mtp_config = get_mtp_config(model)
    load_config = deepcopy(model.config)
    load_config.get_mtp_config = lambda: deepcopy(mtp_config)
    load_config.get_text_config().num_mtp_layers = mtp_config.num_hidden_layers
    with patch_attr(model, "config", load_config):
        draft = Glm5NextMtpModel(model, 1)
    draft.apply(_init_weights)
    # The checkpoint stores per-expert 2D experts, so linearize before writing
    # (this is also what the loader does for the draft when it loads it).
    linearize_moe(draft)

    shard = os.path.join(source, "model.safetensors")
    weights = load_file(shard)
    prefix = f"model.language_model.layers.{MTP_LAYER}."
    for name, tensor in draft.layers[0].state_dict().items():
        # Inverse of the adapter's renames: ``layers.0.mtp_block.*`` is stored
        # bare, and the draft's ``post_norm`` is ``shared_head.norm`` on disk.
        name = name.removeprefix("mtp_block.")
        if name == "post_norm.weight":
            name = "shared_head.norm.weight"
        weights[prefix + name] = tensor.contiguous().to(torch.bfloat16)
    save_file(weights, shard, metadata={"format": "pt"})


@pytest.fixture(scope="module")
def real_model(tmp_path_factory):
    """A tiny GLM-5.3-Flash loaded through llm-compressor's real pipeline."""
    from llmcompressor.utils import load_context

    torch.manual_seed(0)
    cfg = _tiny_config()
    with torch.device("meta"):
        model = Glm5NextForConditionalGeneration(cfg)
    model.to_empty(device="cpu").to(torch.bfloat16)
    model.apply(_init_weights)
    model.config.dtype = torch.bfloat16

    source = str(tmp_path_factory.mktemp("glm53_flash_source"))
    model.save_pretrained(source)
    _write_mtp_checkpoint(source, model, model.model.language_model)

    with load_context(Glm5NextForConditionalGeneration):
        loaded = Glm5NextForConditionalGeneration.from_pretrained(
            source, dtype=torch.bfloat16, device_map="cpu"
        )
    assert hasattr(loaded, "mtp") and len(loaded.mtp.layers) == 1
    loaded._test_checkpoint_dir = source  # consumed by the layout guard test
    return loaded


class TestCheckpointLayout:
    """Guard the fixture against the released checkpoint's real MTP layout.

    These facts were verified on the actual GLM-5.3-Flash checkpoint
    (``layers.45``: 1760 tensors). If the fixture drifts, the MTP loading
    tested below no longer reflects reality.
    """

    def test_draft_keys_match_released_layout(self, real_model):
        import re

        from safetensors import safe_open

        # A tiny model saves as a single shard without an index file.
        shards = sorted(
            f for f in os.listdir(real_model._test_checkpoint_dir) if f.endswith(".safetensors")
        )
        keys = []
        for shard in shards:
            with safe_open(os.path.join(real_model._test_checkpoint_dir, shard), "pt") as f:
                keys += list(f.keys())
        keys = [k for k in keys if f".layers.{MTP_LAYER}." in k]
        assert keys, "no draft tensors written"
        # No ``mtp_block`` segment anywhere in the checkpoint.
        assert not any("mtp_block" in k for k in keys)
        # Experts are per-expert 2D, never fused 3D.
        experts = [k for k in keys if ".mlp.experts." in k]
        assert experts and all(re.search(r"\.experts\.\d+\.(gate|up|down)_proj\.", k) for k in experts)
        assert not any(re.search(r"\.experts\.(gate_up_proj|down_proj)\.", k) for k in keys)
        # Head siblings are flat under the layer.
        for sib in ("enorm.weight", "hnorm.weight", "eh_proj.weight", "shared_head.norm.weight"):
            assert f"model.language_model.layers.{MTP_LAYER}.{sib}" in keys, sib


@pytest.fixture(scope="module")
def matched(real_model):
    """name -> quant type ("W4A4" / "W8A8") for every module the recipe quantizes."""
    build_recipe, _ = _load_recipe_builder()
    modifier = build_recipe(get_config_layer_types(real_model))[0]
    config = modifier.resolve_quantization_config()

    target_to_group = OrderedDict(
        (target, group)
        for group, scheme in config.config_groups.items()
        for target in scheme.targets
    )

    def name_matches(name: str, target: str) -> bool:
        return bool(re.match(target.removeprefix("re:"), name))

    result = {}
    for name, _ in match_named_modules(real_model, target_to_group, config.ignore):
        by_name = [
            t for t in target_to_group if t != "Linear" and name_matches(name, t)
        ]
        result[name] = _GROUP_TO_QUANT_TYPE[
            target_to_group[by_name[0] if by_name else "Linear"]
        ]
    return result


def _expected_scope(names: list[str]) -> dict[str, str]:
    """The intended W4A4 scope for GLM-5.3-Flash, computed independently.

    Expressed as include/exclude fnmatch patterns over module names (exclude
    wins); only ``nn.Linear`` modules qualify. ``q_a_proj`` / ``q_b_proj`` /
    ``kv_a_proj_with_mqa`` exist only on DSA layers, so a name glob suffices;
    ``o_proj`` exists on GDN layers too and is enumerated by DSA layer index
    (the GDN ``o_proj`` stays BF16). This is deliberately a separate, simpler
    implementation than the recipe's regex targets so that the two can be
    compared as independent statements of the same scope.
    """

    def hit(name, patterns):
        return any(fnmatch.fnmatch(name, p) for p in patterns)

    result = {}
    for name in names:
        if name.startswith("model.visual"):
            continue
        m = re.search(r"\.layers\.(\d+)\.", name)
        layer = int(m.group(1)) if m else None
        # The MTP draft is the layer after the backbone in the checkpoint; here
        # it lives under the top-level ``mtp`` attribute.
        is_draft = name.startswith(("mtp.", "model.mtp."))
        if layer is None and not is_draft:
            continue

        if hit(name, ["*mlp.experts.*"]):
            result[name] = "W4A4"
        elif hit(name, ["*mlp*"]) and not hit(name, ["*gate", "*mlp.experts.*"]):
            result[name] = "W8A8"
        elif name.endswith(
            (".self_attn.q_a_proj", ".self_attn.q_b_proj", ".self_attn.kv_a_proj_with_mqa")
        ) or (
            (is_draft or layer in DSA_LAYERS) and name.endswith(".self_attn.o_proj")
        ):
            # These three projections only exist on DSA layers, so the name
            # glob is safe; o_proj exists on GDN layers too and is enumerated.
            result[name] = "W8A8"
    return result


class TestRealModelScope:
    def test_scope_matches_expected(self, real_model, matched):
        linears = [
            n for n, m in real_model.named_modules() if isinstance(m, torch.nn.Linear)
        ]
        expected = _expected_scope(linears)
        assert set(matched) == set(expected), (
            f"quantized but should not be: {sorted(set(matched) - set(expected))[:6]}\n"
            f"should be quantized but were not: {sorted(set(expected) - set(matched))[:6]}"
        )
        assert all(matched[n] == expected[n] for n in expected)

    def test_counts_follow_the_release_layout(self, matched):
        counts = Counter(matched.values())
        moe_layers = N_LAYERS - DENSE_LAYERS  # 42
        assert counts["W4A4"] == (moe_layers + 1) * N_EXPERTS * 3
        assert counts["W8A8"] == (
            DENSE_LAYERS * 3 + (moe_layers + 1) * 3 + len(DSA_LAYERS) * 4 + 4
        )

    def test_gdn_and_sensitive_modules_stay_bf16(self, real_model, matched):
        for name, module in real_model.named_modules():
            if not isinstance(module, torch.nn.Linear):
                continue
            sensitive = (
                name.startswith("model.visual")
                or name.endswith(("kv_b_proj", "mlp.gate", "lm_head"))
                or ".indexer." in name
                or ".shared_head." in name
                or name.endswith("eh_proj")
            )
            is_gdn_attn = (
                ".self_attn." in name
                and name.startswith("model.language_model.layers.")
                and int(re.search(r"\.layers\.(\d+)\.", name).group(1)) not in DSA_LAYERS
            )
            if sensitive or is_gdn_attn:
                assert name not in matched, name


class TestRealModelQuantization:
    def test_draft_matches_its_own_group_not_the_catch_all(self, real_model):
        """The MTP DSA projections must hit the ``dsa_attention`` targets.

        llm-compressor attaches the draft as the top-level ``mtp`` attribute
        (``mtp.layers.0.mtp_block.*``), not ``model.mtp.*``. A wrong prefix
        makes those targets silently fall through to the ``Linear`` catch-all;
        the result only looks right while both groups happen to share an
        observer, so pin the group assignment itself.
        """
        build_recipe, _ = _load_recipe_builder()
        modifier = build_recipe(get_config_layer_types(real_model))[0]
        config = modifier.resolve_quantization_config()
        targets = config.config_groups["dsa_attention"].targets
        draft_names = [
            n
            for n, m in real_model.named_modules()
            if n.startswith("mtp.") and isinstance(m, torch.nn.Linear)
        ]
        assert draft_names, "draft not attached as top-level `mtp`"
        hit = {
            n
            for n in draft_names
            if any(re.match(t.removeprefix("re:"), n) for t in targets)
        }
        expected = {
            n
            for n in draft_names
            if n.endswith(("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "o_proj"))
        }
        assert hit == expected and len(hit) == 4, (sorted(hit), sorted(expected))

    def test_datafree_pipeline_quantizes_with_intended_observers(self, real_model, matched):
        from llmcompressor import oneshot

        build_recipe, _ = _load_recipe_builder()
        modifier = build_recipe(get_config_layer_types(real_model))[0]
        assert modifier.requires_calibration_data is False

        oneshot(model=real_model, recipe=[modifier], pipeline="datafree")

        checked = {"mxfp4_ceil_x": 0, "mxfp8_mse_round": 0}
        for name, group in matched.items():
            module = dict(real_model.named_modules())[name]
            scheme = module.quantization_scheme
            expected = "mxfp4_ceil_x" if group == "W4A4" else "mxfp8_mse_round"
            assert scheme.weights.observer == expected, (name, scheme.weights.observer)
            assert hasattr(module, "weight_scale") or module.quantization_status == "compressed", name
            checked[expected] += 1
        # The MTP draft went through the same observers (not downgraded).
        draft = [n for n in matched if n.startswith(("mtp.", "model.mtp."))]
        assert draft, "MTP draft modules were not quantized"

    def test_unquantized_modules_keep_bf16_weights(self, real_model, matched):
        for name, module in real_model.named_modules():
            if isinstance(module, torch.nn.Linear) and name not in matched:
                assert module.weight.dtype == torch.bfloat16, name
                assert not hasattr(module, "weight_scale"), name

    def test_compressed_checkpoint_round_trips(self, real_model, matched, tmp_path):
        out = str(tmp_path / "quantized")
        real_model.save_pretrained(out, save_compressed=True)

        with open(os.path.join(out, "config.json")) as fh:
            qcfg = json.load(fh)["quantization_config"]
        assert qcfg["format"] == "mixed-precision"
        assert {s["format"] for s in qcfg["config_groups"].values()} == {
            "mxfp4-pack-quantized",
            "mxfp8-quantized",
        }
        # Every input activation stays dynamic: no activation scales on disk.
        assert all(
            s["input_activations"]["dynamic"] is True
            for s in qcfg["config_groups"].values()
        )

        from safetensors import safe_open

        scales = {}
        with safe_open(os.path.join(out, "model.safetensors"), "pt") as f:
            keys = list(f.keys())
            for k in keys:
                if k.endswith("weight_scale"):
                    scales[k] = f.get_slice(k).get_dtype()
        # E8M0 shared scales are stored as uint8 bytes.
        assert scales and all(dt == "U8" for dt in scales.values())
        # No activation / KV-cache scales ship with the checkpoint.
        assert not any(
            k.endswith(("input_scale", "input_zero_point", "fa_q.scale", "fa_k.scale"))
            for k in keys
        )
        # MXFP4 experts are packed (uint8, columns halved); MXFP8 is float8.
        dtypes = {}
        with safe_open(os.path.join(out, "model.safetensors"), "pt") as f:
            for k in keys:
                if k.endswith(("weight_packed", "weight")) and ".mlp." in k:
                    sl = f.get_slice(k)
                    dtypes[k] = (sl.get_dtype(), tuple(sl.get_shape()))
        packed = {k: v for k, v in dtypes.items() if k.endswith("weight_packed")}
        assert packed and all(v[0] == "U8" for v in packed.values())
        assert all(".experts." in k for k in packed)
        mxfp8 = {
            k: v
            for k, v in dtypes.items()
            if k.endswith("down_proj.weight") and "shared_experts" in k
        }
        assert mxfp8 and all(v[0] == "F8_E4M3" for v in mxfp8.values())
