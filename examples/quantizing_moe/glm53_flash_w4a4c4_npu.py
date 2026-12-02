"""Quantize GLM-5.3-Flash to W4A4 with the msmodelslim (ModelSlim) W4A4 recipe.

Aligned with the msmodelslim ``best_practice.yaml`` of the Org-1134 reference
product: the same quantization scope and the same weight-scale algorithms,
without SmoothQuant and without any KV-cache scale in the checkpoint.

Scope (the only quantized modules; everything else stays BF16):

  routed experts (gate/up/down)              W4A4  MXFP4   all MoE layers incl. MTP
  shared_experts (gate/up/down)              W8A8  MXFP8   all MoE layers incl. MTP
  dense MLP (gate/up/down)                   W8A8  MXFP8   L0-L2
  DSA attention (q_a/q_b/kv_a_with_mqa/o)    W8A8  MXFP8   DSA layers only

  Not quantized: lm_head, embeddings, norms, hyper-connections, the router
  (``mlp.gate``), ``kv_b_proj``, the whole indexer, every GDN (linear
  attention) projection *including o_proj*, the vision tower and the MTP
  head modules (``eh_proj``, ``shared_head``).

Weight algorithms (activation quantization is dynamic and never stored):

  MXFP8 weights   ``mxfp8_mse_round``  -- per-block floor/ceil candidates
                    compared by QDQ mean squared error (msmodelslim
                    ``mse_round``)
  MXFP4 weights   ``mxfp4_ceil_x``     -- ``ceil(log2(absmax / 7.25 + eps))``
                    (msmodelslim ``ceil_x``). The observer's default grid
                    search is disabled with ``maxshrink=0`` so it reproduces
                    the fixed formula; msmodelslim's ``enable_search`` (which
                    searches the divisor) is off by default.

Both observers are data-free: the whole pipeline needs no calibration data
and no forward pass. The MTP draft layer is quantized with the same
algorithms as the backbone (``force_datafree`` keeps explicit data-free
observers on the ``model.mtp`` subtree).

Differences from ``glm53_flash_w4a4c8_npu.py`` (the HiF8 recipe):

  * no ``SmoothQuantModifier``            -- the reference product has no smooth pass
  * no ``compute_dsa_kv_scale`` / no KV scales, no ``pipeline="sequential"``,
    no calibration dataset                 -- the W4A4C4 KV cache is quantized at
    inference time by vllm-ascend (``--kv-cache-dtype mxfp4``)
  * GDN ``o_proj`` and the whole indexer stay BF16; the DSA ``o_proj`` set is
    derived from ``config.layer_types`` instead of a hardcoded layer list

Run (physical card 3, plain python, no torchrun):

    python examples/quantizing_moe/glm53_flash_w4a4c4_npu.py
"""

import glob
import os
import shutil

# ASCEND_RT_VISIBLE_DEVICES is read by torch_npu at import time; it must be set
# before ``import torch_npu``.
os.environ.setdefault(
    "ASCEND_RT_VISIBLE_DEVICES", os.environ.get("NPU_VISIBLE_DEVICES", "3")
)

import torch
import torch_npu  # noqa: F401  (registers the "npu" device; must follow `import torch`)

from compressed_tensors.quantization.quant_scheme import (
    MXFP4,
    MXFP8,
    QuantizationScheme,
)
from transformers import AutoTokenizer, Glm5NextForConditionalGeneration

from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.modifiers.transform.utils.hybrid_attention import (
    get_config_layer_types,
)
from llmcompressor.utils import load_context

# --- NPU pre-flight: fail fast instead of silently compressing on CPU -------
if not torch.npu.is_available():
    raise RuntimeError(
        "torch_npu reports no available NPU. Check that "
        f"ASCEND_RT_VISIBLE_DEVICES={os.environ['ASCEND_RT_VISIBLE_DEVICES']} "
        "points at a usable card and that the CANN environment is sourced."
    )
_accel = torch.accelerator.current_accelerator()
if _accel is None or _accel.type != "npu":
    raise RuntimeError(
        f"torch.accelerator.current_accelerator() is {_accel!r}, expected npu. "
        "llm-compressor resolves its main device through torch.accelerator, so "
        "without npu registered there it would silently compress on CPU. "
        "Upgrade torch_npu/CANN to a build that registers with torch.accelerator."
    )
DEVICE = torch.device("npu", 0)  # the single visible (physical card 3) device
print(
    f"[glm53-flash-w4a4c4] compressing on {DEVICE} "
    f"(physical card {os.environ['ASCEND_RT_VISIBLE_DEVICES']})"
)

# --- Inputs ------------------------------------------------------------------
MODEL_PATH = os.environ.get("GLM53_FLASH_MODEL", "/mnt/share/y00506514/GLM-5.3-Flash")
OUTPUT_PATH = os.environ.get(
    "GLM53_FLASH_OUTPUT", "/mnt/share/y00506514/GLM-5.3-Flash-W4A4C4"
)
if not os.path.isdir(MODEL_PATH):
    raise FileNotFoundError(
        f"Model checkpoint dir not found: {MODEL_PATH}. Set GLM53_FLASH_MODEL to "
        "the dequantized BF16 GLM-5.3-Flash checkpoint."
    )

with load_context(Glm5NextForConditionalGeneration):
    # GLM-5.3-Flash is a vision-language MoE model, so it must be loaded with its
    # `Glm5NextForConditionalGeneration` class (not `AutoModelForCausalLM`) in
    # order to keep the vision tower. `auto_offload` keeps all weights on host
    # memory. `load_context` also loads the MTP draft layer through the
    # ``glm5_next_text`` adapter and linearizes the MoE experts into plain
    # ``nn.Linear`` modules so they can be quantized individually.
    model = Glm5NextForConditionalGeneration.from_pretrained(
        MODEL_PATH,
        device_map="auto_offload",
    )
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

# --- Recipe ------------------------------------------------------------------
# Weight observers are set per scheme (not via the modifier-level
# ``weight_observer``) so the MXFP4 and MXFP8 groups use different algorithms.
#
# ``mxfp4_ceil_x`` defaults to a per-group MSE grid search (``maxshrink=0.875``)
# on top of the ceil_x exponent. msmodelslim's ceil_x is the fixed formula
# only, so the search is disabled with ``maxshrink=0``: an empty grid makes the
# observer return the ceil_x exponent itself.
MXFP4_WEIGHTS = MXFP4["weights"].model_copy(
    update={
        "observer": "mxfp4_ceil_x",
        "observer_kwargs": {"maxshrink": 0.0},
    }
)
MXFP8_WEIGHTS = MXFP8["weights"].model_copy(
    update={"observer": "mxfp8_mse_round"}
)


def _join(values) -> str:
    """Regex alternation such as ``3|7|11``."""
    return "|".join(str(v) for v in values)


def dsa_layers(layer_types: list[str]) -> list[int]:
    """Indices of the backbone DSA (``indexed_attention``) layers."""
    return [i for i, t in enumerate(layer_types) if t == "indexed_attention"]


def gdn_layers(layer_types: list[str]) -> list[int]:
    """Indices of the backbone GDN (linear attention) layers."""
    return [i for i, t in enumerate(layer_types) if t != "indexed_attention"]


# The backbone lives under ``model.language_model``; llm-compressor attaches
# the MTP draft as the top-level attribute ``mtp`` (``mtp.layers.0.mtp_block.*``).
# Both are matched explicitly so the GDN exclusion below cannot leak into the
# draft (which also has a ``layers.0``).
BACKBONE = r"model\.language_model\.layers\."
DRAFT = r"mtp\.layers\.0\.mtp_block\."

_DSA_PROJECTIONS = r"(q_a_proj|q_b_proj|kv_a_proj_with_mqa|o_proj)$"


def build_recipe(layer_types: list[str]) -> list[QuantizationModifier]:
    """The msmodelslim-aligned W4A4 recipe for GLM-5.3-Flash.

    :param layer_types: ``config.layer_types`` of the text backbone; DSA
        layers are ``indexed_attention``, every other layer is a GDN layer
    :return: a single ``QuantizationModifier`` with the scope and the
        per-scheme weight observers described in the module docstring
    """
    dsa = _join(dsa_layers(layer_types))
    gdn = _join(gdn_layers(layer_types))
    return [
        QuantizationModifier(
            config_groups={
                # Router experts -> W4A4 (MXFP4, ceil_x). Listed first so its
                # name-based regex targets take priority over the `Linear`
                # catch-all below. Covers backbone and MTP draft experts.
                "routed_experts": QuantizationScheme(
                    targets=[r"re:.*mlp\.experts\..*(gate|up|down)_proj$"],
                    weights=MXFP4_WEIGHTS,
                    input_activations=MXFP4["input_activations"],
                ),
                # DSA attention projections -> W8A8 (MXFP8, mse_round).
                # Enumerated by layer so GDN attention never matches; name
                # regexes beat the `Linear` catch-all on specificity.
                "dsa_attention": QuantizationScheme(
                    targets=[
                        rf"re:{BACKBONE}({dsa})\.self_attn\.{_DSA_PROJECTIONS}",
                        rf"re:{DRAFT}self_attn\.{_DSA_PROJECTIONS}",
                    ],
                    weights=MXFP8_WEIGHTS,
                    input_activations=MXFP8["input_activations"],
                ),
                # Shared experts + dense MLP -> W8A8 (MXFP8, mse_round).
                # `Linear` matches every nn.Linear not captured above and not
                # ignored.
                "shared_and_dense_mlp": QuantizationScheme(
                    targets=["Linear"],
                    weights=MXFP8_WEIGHTS,
                    input_activations=MXFP8["input_activations"],
                ),
            },
            ignore=[
                r"re:.*visual.*",  # vision tower stays full precision
                r"re:.*lm_head",
                r"re:.*mlp\.gate$",  # MoE router
                r"re:.*embed_tokens$",
                # Hyper-connections and norms are bare parameters in
                # GLM-5.3-Flash; listed explicitly so a future implementation
                # that wraps them in nn.Linear still stays BF16.
                r"re:.*\.(attn_hc|ffn_hc)$",
                r"re:.*norm$",
                # MTP head modules stay BF16 (eh_proj / shared_head / norms)
                r"re:.*\.(eh_proj|shared_head)",
                # Whole indexer stays BF16 (wk / wq_b / weights_proj / norms)
                r"re:.*self_attn\.indexer\..*",
                # DSA up-projection stays BF16
                r"re:.*self_attn\.kv_b_proj$",
                # GDN (linear attention) layers: every projection stays BF16,
                # including o_proj. Enumerated positively so the MTP draft's
                # own ``layers.0`` is never touched.
                rf"re:{BACKBONE}({gdn})\.self_attn\..*",
            ],
        ),
    ]


layer_types = get_config_layer_types(model)
if layer_types is None:
    raise ValueError(
        "GLM-5.3-Flash W4A4C4 requires config.layer_types to identify the DSA "
        "(indexed_attention) layers."
    )
print(
    f"[glm53-flash-w4a4c4] DSA layers: {dsa_layers(layer_types)} "
    f"({len(dsa_layers(layer_types))} layers)"
)
print(
    f"[glm53-flash-w4a4c4] GDN layers: {len(gdn_layers(layer_types))} layers "
    "(attention kept BF16)"
)
recipe = build_recipe(layer_types)

# Apply the recipe. Both weight observers are data-free and every activation
# is dynamic, so llm-compressor infers the data-free pipeline: no calibration
# forward pass, each module's weights are observed and quantized directly.
# The MTP draft is quantized by the same pass (it is a persistent module that
# the data-free pipeline visits like any other).
oneshot(
    model=model,
    recipe=recipe,
    pipeline="datafree",
)

# Save to disk in compressed-tensors format. MXFP4 weights are stored as
# packed uint8 with uint8 E8M0 scales, MXFP8 weights as float8_e4m3fn with
# uint8 E8M0 scales, unquantized modules as BF16. vllm-ascend consumes this
# format directly (W4A4_MXFP4 / W8A8_MXFP8) when served with
# ``--kv-cache-dtype mxfp4``.
model.generation_config.top_p = None
SAVE_DIR = OUTPUT_PATH
model.save_pretrained(SAVE_DIR, save_compressed=True)
tokenizer.save_pretrained(SAVE_DIR)

# --- Copy processor-side files (save_pretrained does not write them) --------
# For a VL model (vision tower stays BF16 above), vllm serve additionally needs
# the processor / image / video preprocessor configs and any custom remote-code
# modules -- none of which are emitted here. Copy them from the source
# checkpoint so the output is directly serveable without manual patching.
_PROCESSOR_SIDE_FILES = (
    "processor_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "chat_template.jinja",
)
for fn in _PROCESSOR_SIDE_FILES:
    src = os.path.join(MODEL_PATH, fn)
    if os.path.isfile(src):
        shutil.copy2(src, os.path.join(SAVE_DIR, fn))

for src in glob.glob(os.path.join(MODEL_PATH, "*.py")):
    shutil.copy2(src, os.path.join(SAVE_DIR, os.path.basename(src)))

print(f"[glm53-flash-w4a4c4] saved quantized model to {SAVE_DIR}")
