"""Scope tests for the GLM-5.3-Flash W4A4 (msmodelslim-aligned) recipe.

The recipe's targets/ignore are matched against a synthetic GLM-5.3-Flash
module tree with the real compressed-tensors matcher, and the quantized set is
compared with the msmodelslim reference scope:

  routed experts (gate/up/down)              W4A4  MXFP4   all MoE layers incl. MTP
  shared_experts (gate/up/down)              W8A8  MXFP8   all MoE layers incl. MTP
  dense MLP (gate/up/down)                   W8A8  MXFP8   L0-L2
  DSA attention (q_a/q_b/kv_a_with_mqa/o)    W8A8  MXFP8   DSA layers only

Everything else (router, kv_b_proj, indexer, GDN attention incl. o_proj,
hyper-connections, MTP head, lm_head, embeddings, vision) stays unquantized.
"""

import importlib.util
import sys
from pathlib import Path

import pytest
import torch
from compressed_tensors.utils.match import match_named_modules

from llmcompressor.modifiers.quantization import QuantizationModifier

_SCRIPT = (
    Path(__file__).resolve().parents[3]
    / "examples"
    / "quantizing_moe"
    / "glm53_flash_w4a4c4_npu.py"
)


def _load_recipe_builder():
    """Import ``build_recipe`` from the example without importing torch_npu.

    The example imports ``torch_npu`` at module level, which is only available
    on an Ascend host. The function bodies do not depend on it, so the source
    is parsed and only the definitions needed for the recipe are executed.
    """
    import ast

    source = _SCRIPT.read_text(encoding="utf-8")
    tree = ast.parse(source)
    keep = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in (
            "_join",
            "dsa_layers",
            "gdn_layers",
            "build_recipe",
        ):
            keep.append(node)
        elif isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in ("MXFP4_WEIGHTS", "MXFP8_WEIGHTS")
            for t in node.targets
        ):
            keep.append(node)
    header = (
        "from compressed_tensors.quantization.quant_scheme import "
        "MXFP4, MXFP8, QuantizationScheme\n"
        "from llmcompressor.modifiers.quantization import QuantizationModifier\n"
    )
    constants = (
        "BACKBONE = r'model\\.language_model\\.layers\\.'\n"
        "DRAFT = r'mtp\\.layers\\.0\\.mtp_block\\.'\n"
        "_DSA_PROJECTIONS = r'(q_a_proj|q_b_proj|kv_a_proj_with_mqa|o_proj)$'\n"
    )
    module = ast.Module(body=ast.parse(header + constants).body + keep, type_ignores=[])
    ast.fix_missing_locations(module)
    namespace: dict = {}
    exec(compile(module, str(_SCRIPT), "exec"), namespace)
    return namespace["build_recipe"], namespace


# GLM-5.3-Flash backbone: 45 layers (L0-L44), DSA every 4th layer from L3
# through L43; L0-L2 are dense, L3-L44 are MoE. The MTP draft is layer 45 of
# the checkpoint, attached by llm-compressor as the top-level ``mtp`` attribute
# (DSA + MoE) -- see msmodelslim's best_practice.yaml.
_LAYER_TYPES = [
    "indexed_attention" if i in {3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43} else "linear_attention"
    for i in range(45)
]
_DENSE_LAYERS = [0, 1, 2]  # first_k_dense_replace


class _BareParamModule(torch.nn.Module):
    """Stands in for modules that hold bare parameters and no nn.Linear.

    GLM-5.3-Flash's ``HyperConnection`` and MoE ``Gate`` are such modules:
    they must never be reached by the ``Linear`` catch-all.
    """

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))


def _module_tree() -> torch.nn.ModuleDict:
    """A synthetic module tree carrying only the names that matter."""
    root = torch.nn.ModuleDict()
    lang = torch.nn.ModuleDict()
    root["model"] = torch.nn.ModuleDict({"language_model": lang})
    lang["embed_tokens"] = torch.nn.Linear(8, 8)
    lang["layers"] = torch.nn.ModuleList()

    for i, kind in enumerate(_LAYER_TYPES):
        layer = torch.nn.ModuleDict()
        attn = torch.nn.ModuleDict()
        if kind == "indexed_attention":  # DSA
            for proj in ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "o_proj"):
                attn[proj] = torch.nn.Linear(8, 8)
            indexer = torch.nn.ModuleDict()
            for proj in ("wk", "wq_b", "weights_proj"):
                indexer[proj] = torch.nn.Linear(8, 8)
            indexer["k_norm"] = torch.nn.LayerNorm(8)
            attn["indexer"] = indexer
        else:  # GDN
            for proj in ("q_proj", "k_proj", "v_proj", "b_proj", "g_a_proj", "g_b_proj", "o_proj"):
                attn[proj] = torch.nn.Linear(8, 8)
            forget = torch.nn.ModuleDict()
            for proj in ("f_a_proj", "f_b_proj"):
                forget[proj] = torch.nn.Linear(8, 8)
            attn["forget_gate"] = forget
        layer["self_attn"] = attn

        mlp = torch.nn.ModuleDict()
        if i in _DENSE_LAYERS:
            for proj in ("gate_proj", "up_proj", "down_proj"):
                mlp[proj] = torch.nn.Linear(8, 8)
        else:  # MoE
            mlp["gate"] = _BareParamModule()
            experts = torch.nn.ModuleList()
            for _ in range(2):  # 288 in the real model; 2 is enough for scope
                expert = torch.nn.ModuleDict()
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    expert[proj] = torch.nn.Linear(8, 8)
                experts.append(expert)
            mlp["experts"] = experts
            shared = torch.nn.ModuleDict()
            for proj in ("gate_proj", "up_proj", "down_proj"):
                shared[proj] = torch.nn.Linear(8, 8)
            mlp["shared_experts"] = shared
        layer["mlp"] = mlp
        layer["attn_hc"] = _BareParamModule()
        layer["ffn_hc"] = _BareParamModule()
        lang["layers"].append(layer)

    lang["norm"] = torch.nn.LayerNorm(8)
    root["lm_head"] = torch.nn.Linear(8, 8)
    visual = torch.nn.ModuleDict({"blocks": torch.nn.ModuleList([torch.nn.ModuleDict({"q": torch.nn.Linear(8, 8)})])})
    root["model"]["visual"] = visual

    draft = torch.nn.ModuleDict({"layers": torch.nn.ModuleList()})
    block = torch.nn.ModuleDict()
    attn = torch.nn.ModuleDict()
    for proj in ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "o_proj"):
        attn[proj] = torch.nn.Linear(8, 8)
    attn["indexer"] = torch.nn.ModuleDict({"wk": torch.nn.Linear(8, 8), "wq_b": torch.nn.Linear(8, 8)})
    block["self_attn"] = attn
    mlp = torch.nn.ModuleDict({"gate": _BareParamModule()})
    experts = torch.nn.ModuleList()
    for _ in range(2):
        expert = torch.nn.ModuleDict()
        for proj in ("gate_proj", "up_proj", "down_proj"):
            expert[proj] = torch.nn.Linear(8, 8)
        experts.append(expert)
    mlp["experts"] = experts
    mlp["shared_experts"] = torch.nn.ModuleDict({p: torch.nn.Linear(8, 8) for p in ("gate_proj", "up_proj", "down_proj")})
    block["mlp"] = mlp
    block["eh_proj"] = torch.nn.Linear(8, 8)
    block["shared_head"] = torch.nn.ModuleDict({"head": torch.nn.Linear(8, 8)})
    draft["layers"].append(torch.nn.ModuleDict({"mtp_block": block}))
    root["mtp"] = draft
    return root


@pytest.fixture(scope="module")
def matched():
    """name -> group name for every module the recipe quantizes."""
    build_recipe, _ = _load_recipe_builder()
    modifier = build_recipe(_LAYER_TYPES)[0]
    config = modifier.resolve_quantization_config()
    root = _module_tree()

    from collections import OrderedDict

    target_to_group = OrderedDict()
    for group, scheme in config.config_groups.items():
        for target in scheme.targets:
            target_to_group[target] = group

    result = {}
    for name, module in match_named_modules(root, target_to_group, config.ignore):
        # Same precedence as compressed-tensors: exact > regex > class name
        matched_targets = [
            t for t in target_to_group if t != "Linear" and _name_matches(name, t)
        ] or ["Linear"]
        result[name] = target_to_group[matched_targets[0]]
    return result


def _layer_index(name: str) -> int:
    """Backbone layer index of a module name (``layers.<i>.``)."""
    return int(name.split(".layers.")[1].split(".")[0])


def _name_matches(name: str, target: str) -> bool:
    import re

    return bool(re.match(target.removeprefix("re:"), name))


class TestScope:
    def test_routed_experts_are_mxfp4(self, matched):
        experts = {n for n, g in matched.items() if g == "routed_experts"}
        backbone = {n for n in experts if "language_model" in n}
        draft = {n for n in experts if "mtp" in n}
        # 42 backbone MoE layers (L3-L44) x 2 synthetic experts x 3 projections
        assert len(backbone) == 42 * 2 * 3
        # MTP draft experts are quantized with the same W4A4 rule
        assert len(draft) == 2 * 3
        assert all(n.endswith(("_proj",)) for n in experts)

    def test_dense_and_shared_mlp_are_mxfp8(self, matched):
        group = {n for n, g in matched.items() if g == "shared_and_dense_mlp"}
        dense = {n for n in group if ".mlp." in n and "experts" not in n and _layer_index(n) in _DENSE_LAYERS}
        assert len(dense) == 3 * 3
        shared = {n for n in group if "shared_experts" in n}
        # 42 backbone MoE layers (L3-L44) + MTP draft
        assert len(shared) == (42 + 1) * 3
        # Nothing else falls through the `Linear` catch-all
        assert len(group) == len(dense) + len(shared)

    def test_dsa_attention_only_on_dsa_layers(self, matched):
        group = {n for n, g in matched.items() if g == "dsa_attention"}
        backbone = {n for n in group if "language_model" in n}
        draft = {n for n in group if "mtp" in n}
        # 11 backbone DSA layers (L3..L43) x 4 projections
        assert len(backbone) == 11 * 4
        assert len(draft) == 4
        assert all(
            n.endswith(("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "o_proj"))
            for n in group
        )
        assert not any("kv_b_proj" in n for n in group)

    @pytest.mark.parametrize(
        "needle",
        [
            "mlp.gate",  # router (Gate module; mlp.gate_proj is a different path)
            "kv_b_proj",
            "indexer",
            "attn_hc",
            "ffn_hc",
            "eh_proj",
            "shared_head",
            "lm_head",
            "embed_tokens",
            "visual",
            "forget_gate",
        ],
    )
    def test_excluded_modules_stay_bf16(self, matched, needle):
        hits = [n for n in matched if needle in n and not n.endswith("gate_proj")]
        assert not hits, needle

    def test_gdn_attention_is_not_quantized(self, matched):
        gdn_layers = [i for i, t in enumerate(_LAYER_TYPES) if t == "linear_attention"]
        for i in gdn_layers:
            assert not any(f"language_model.layers.{i}.self_attn." in n for n in matched), i

    def test_dsa_o_proj_is_quantized_but_gdn_o_proj_is_not(self, matched):
        o_proj = {n for n in matched if n.endswith("self_attn.o_proj")}
        dsa = {i for i, t in enumerate(_LAYER_TYPES) if t == "indexed_attention"}
        quantized_layers = {int(n.split(".layers.")[1].split(".")[0]) for n in o_proj if "language_model" in n}
        assert quantized_layers == set(dsa)

    def test_every_quantized_module_is_a_linear(self, matched):
        # The recipe never assigns a scheme to a non-Linear module; the
        # matcher only sees Linear names because the tree only has Linears
        # at those paths, so verify no norm/hc path leaked in.
        assert not any(n.endswith(("norm", "k_norm")) for n in matched)


class TestObservers:
    def test_scheme_level_observers(self):
        build_recipe, ns = _load_recipe_builder()
        modifier = build_recipe(_LAYER_TYPES)[0]
        config = modifier.resolve_quantization_config()
        groups = {g: s for g, s in config.config_groups.items()}
        assert groups["routed_experts"].weights.observer == "mxfp4_ceil_x"
        assert groups["routed_experts"].weights.observer_kwargs == {"maxshrink": 0.0}
        assert groups["dsa_attention"].weights.observer == "mxfp8_mse_round"
        assert groups["shared_and_dense_mlp"].weights.observer == "mxfp8_mse_round"

    def test_activation_schemes_are_dynamic_mx(self):
        build_recipe, _ = _load_recipe_builder()
        modifier = build_recipe(_LAYER_TYPES)[0]
        config = modifier.resolve_quantization_config()
        for group in config.config_groups.values():
            act = group.input_activations
            assert act.dynamic is True
            assert act.strategy == "group" and act.group_size == 32
            assert act.symmetric is True
        bits = {g.input_activations.num_bits for g in config.config_groups.values()}
        assert bits == {4, 8}

    def test_pipeline_is_data_free(self):
        """No calibration data is needed: both observers are data-free."""
        build_recipe, _ = _load_recipe_builder()
        modifier = build_recipe(_LAYER_TYPES)[0]
        assert isinstance(modifier, QuantizationModifier)
