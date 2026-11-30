"""GLM53 backbone: offline QuaRot -> FlexSmooth -> MinMax/SSZ/MinMax.

Reuses native llm-compressor oneshot, Hadamard, FlexSmooth search, SSZ and CT
export. GLM53 topology, calibration and export helpers live in this example.
The calibration graph includes single-step MTP and native image embeddings.
Image messages are an explicit data extension to the raw-token reference.
"""

import argparse
import copy
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
import random
import re
import stat
import sys
import tempfile
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from types import MethodType

import torch
from compressed_tensors.distributed import is_distributed
from compressed_tensors.offload import (
    OffloadCache,
    align_module_device,
    get_execution_device,
    unwrap_offload_forward,
    update_offload_parameter,
)
from compressed_tensors.quantization import QuantizationStrategy
from loguru import logger
from pydantic import Field, PrivateAttr
from torch import nn
from transformers import Glm5NextForConditionalGeneration, PreTrainedModel
from transformers.models.glm5_next.modeling_glm5_next import (
    Glm5NextTextAttention,
    Glm5NextTextHyperConnection,
    Glm5NextTextLinearAttention,
    Glm5NextTextMLP,
    Glm5NextTextMoE,
    Glm5NextTextRMSNorm,
    Glm5NextTextTopkRouter,
)

from llmcompressor.modeling.moe.linear_experts import ExpertMLPWithGate
from llmcompressor.modifiers import Modifier
from llmcompressor.modifiers.transform.flex_smooth import FlexSmoothModifier
from llmcompressor.modifiers.transform.flex_smooth.mappings import SmoothMapping
from llmcompressor.modifiers.transform.flex_smooth.search import (
    _row_int8,
    _search_candidates,
    search_alpha_beta,
    smooth_scale,
)
from llmcompressor.modifiers.transform.quarot.mappings import (
    NormFusion,
    RotationPlan,
    RotationSpace,
    WeightRotation,
)
from llmcompressor.modifiers.transform.quarot.rotation import (
    make_hadamard_rotation,
    rotate_axis,
)
from llmcompressor.observers.base import Observer


def mtp_count(config):
    count = getattr(config, "num_nextn_predict_layers", 0) or 0
    if count not in (0, 1):
        raise ValueError("This recipe supports zero or one next-token predictor")
    return count


class Glm53MTPDecoder(nn.Module):
    """DSA + sparse MLP, with ordinary residuals and no hyper connections."""

    def __init__(self, config, index):
        super().__init__()
        config = deepcopy(config)
        config.layer_types = [*config.layer_types, "indexed_attention"]
        config.mlp_layer_types = [*config.mlp_layer_types, "sparse"]
        config.indexer_types = [*config.indexer_types, "full"]
        self.block_type = "indexed_attention"
        self.self_attn = Glm5NextTextAttention(config, index)
        self.mlp = Glm5NextTextMoE(config)
        for key in ("input_layernorm", "post_attention_layernorm", "enorm", "hnorm"):
            setattr(
                self, key, Glm5NextTextRMSNorm(config.hidden_size, config.rms_norm_eps)
            )
        self.eh_proj = nn.Linear(2 * config.hidden_size, config.hidden_size, bias=False)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.shared_head = nn.Module()
        self.shared_head.norm = Glm5NextTextRMSNorm(
            config.hidden_size, config.rms_norm_eps
        )
        self.shared_head.head = nn.Linear(
            config.hidden_size, config.vocab_size, bias=False
        )

    def forward(self, hidden_states, attention_mask=None, **kwargs):
        residual = hidden_states
        hidden_states, _, _ = self.self_attn(
            self.input_layernorm(hidden_states), attention_mask=attention_mask, **kwargs
        )
        hidden_states = residual + hidden_states
        hidden_states = hidden_states + self.mlp(
            self.post_attention_layernorm(hidden_states)
        )
        return hidden_states, None


class Glm53RecipeModel(Glm5NextForConditionalGeneration):
    """Register MTP at its checkpoint layer index before the native loader runs."""

    def __init__(self, config):
        super().__init__(config)
        text = config.get_text_config()
        text.num_nextn_predict_layers = mtp_count(text)
        if mtp_count(text):
            self.model.language_model.layers.append(
                Glm53MTPDecoder(text, text.num_hidden_layers)
            )
            self.post_init()
            if (getattr(config, "quarot_config", None) or {}).get(
                "mtp_input_correction"
            ):
                self.rot = nn.Linear(text.hidden_size, text.hidden_size, bias=False)
        # The calibration model stores ordinary convolution/gate parameters in
        # the requested weight dtype. The router correction bias stays FP32.
        self._keep_in_fp32_modules_strict = {"e_score_correction_bias"}

    @property
    def mtp(self):
        # Non-registering view: native save sees loaded MTP and does not append
        # untouched source tensors over the transformed/quantized checkpoint.
        text = self.config.get_text_config()
        return tuple(self.model.language_model.layers[text.num_hidden_layers :])

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        # Native offload/MoE wrappers require a model return, not (model, info).
        # Collect loading diagnostics inside their boundary.
        model, info = PreTrainedModel.from_pretrained.__func__(
            cls, *args, **kwargs, output_loading_info=True
        )
        model._recipe_loading_info = info
        return model


def load_recipe_model(
    source,
    dtype,
    *,
    offload_folder=None,
    device_map="auto_offload",
    linearize_after_load=False,
):
    """Use native MoE conversion/offloading; fail on incomplete MTP checkpoints."""
    from compressed_tensors.offload import load_offloaded_model

    from llmcompressor.modeling.moe.linearize import linearize_moe
    from llmcompressor.utils import load_context

    context = (
        load_offloaded_model(Glm53RecipeModel)
        if linearize_after_load
        else load_context(Glm53RecipeModel, load_mtp=False)
    )
    with context:
        model = Glm53RecipeModel.from_pretrained(
            source,
            dtype=dtype,
            device_map=device_map,
            offload_folder=offload_folder,
        )
    if linearize_after_load:
        model = linearize_moe(model)
    info = model.__dict__.pop("_recipe_loading_info")
    text = model.config.get_text_config()
    aliases = {}
    if mtp_count(text):
        prefix = f"model.language_model.layers.{text.num_hidden_layers}"
        aliases = {
            f"{prefix}.embed_tokens.weight": "model.language_model.embed_tokens",
            f"{prefix}.shared_head.head.weight": "lm_head",
        }
    missing = set(info.get("missing_keys", ())) - aliases.keys()
    if missing or info.get("mismatched_keys") or info.get("error_msgs"):
        raise ValueError(f"Incomplete recipe checkpoint load: {info}")
    # These are independent copies, as their norms will be folded separately.
    # Source extras use the backbone embedding/head even when duplicate keys exist.
    for target, source_name in aliases.items():
        source_module = model.get_submodule(source_name)
        owner, _, key = target.rpartition(".")
        with align_module_device(source_module):
            update_offload_parameter(
                model.get_submodule(owner), key, source_module.weight.detach().clone()
            )
    return model


def shift_input_ids(input_ids):
    """Remove the first zero; when absent remove column zero; append zero."""
    rows, width = input_ids.shape
    first_zero = (input_ids == 0).int().argmax(1)
    columns = torch.arange(width - 1, device=input_ids.device).expand(rows, -1)
    indices = columns + (columns >= first_zero[:, None]).long()
    return torch.cat(
        (input_ids.gather(1, indices), torch.zeros_like(input_ids[:, :1])), 1
    )


def fixed_index_attention(self, hidden_states, attention_mask=None, **kwargs):
    """Calibration-only zero-index sparse selection and FP32 QK/softmax."""
    batch, length = hidden_states.shape[:2]
    q_resid = self.q_a_layernorm(self.q_a_proj(hidden_states))
    query = (
        self.q_b_proj(q_resid).view(batch, length, -1, self.qk_head_dim).transpose(1, 2)
    )
    latent = self.kv_a_proj_with_mqa(hidden_states)
    latent, positional = latent.split((self.kv_lora_rank, self.qk_rope_head_dim), -1)
    projected = self.kv_b_proj(self.kv_a_layernorm(latent))
    projected = projected.view(
        batch, length, -1, self.qk_nope_head_dim + self.v_head_dim
    ).transpose(1, 2)
    key, value = projected.split((self.qk_nope_head_dim, self.v_head_dim), -1)
    positional = positional.view(batch, 1, length, self.qk_rope_head_dim)
    key = torch.cat((key, positional.expand(*key.shape[:-1], -1)), -1)
    # Repeated zero indices select only key 0. Keep the source's finite-min mask
    # and softmax arithmetic instead of shortcutting the attention to value[0].
    mask = query.new_full((batch, 1, length, length), torch.finfo(query.dtype).min)
    mask[..., 0] = 0
    scores = (query.float() @ key.transpose(-2, -1).float()) * self.scaling
    probabilities = (scores + mask).softmax(-1).to(query.dtype)
    output = (
        (probabilities @ value).transpose(1, 2).contiguous().reshape(batch, length, -1)
    )
    return self.o_proj(output), None, None


def calibration_linear_attention(self, hidden_states, **kwargs):
    """Calibration's simplified KDA: convolution, head attention, output gate.

    No convolution activation, causal mask, L2 normalization or recurrent delta
    update. Forget/beta projections execute, but do not enter this graph's output.
    """
    batch, length = hidden_states.shape[:2]
    projected = torch.cat(
        (
            self.q_proj(hidden_states),
            self.k_proj(hidden_states),
            self.v_proj(hidden_states),
        ),
        -1,
    ).transpose(1, 2)
    convolved = self.conv1d(projected)[..., :length].transpose(1, 2)
    query, key, value = [
        part.reshape(batch, length, -1, self.head_dim)
        for part in convolved.split(self.qkv_dim, -1)
    ]
    self.forget_gate(hidden_states)
    torch.sigmoid(self.b_proj(hidden_states))
    query = query * (self.head_dim**-0.5)
    scores = query.float() @ key.transpose(-2, -1).float()
    probabilities = scores.softmax(-1).to(query.dtype)
    output = probabilities @ value
    gate = self.g_b_proj(self.g_a_proj(hidden_states)).view(
        batch, length, -1, self.head_dim
    )
    return self.o_proj(self.o_norm(output, gate).reshape(batch, length, -1))


def calibration_mlp(self, hidden_states):
    """Unclipped FP32 SiLU/product/down projection, returning the input dtype.

    Explicitly promote the down weight at this mixed-dtype boundary: ordinary
    CPU Linear rejects FP32 activation with BF16 weights. No parameter is changed.
    """
    gate = self.gate_proj(hidden_states).float()
    up = self.up_proj(hidden_states).float()
    activated = torch.nn.functional.silu(gate) * up
    output = torch.nn.functional.linear(activated, self.down_proj.weight.float())
    return output.to(hidden_states.dtype)


def calibration_router(self, hidden_states):
    hidden_states = hidden_states.reshape(-1, self.hidden_dim)
    logits = torch.nn.functional.linear(hidden_states.float(), self.weight.float())
    probabilities = logits.sigmoid()
    choices = probabilities + self.e_score_correction_bias
    if self.num_group > 1:
        choices = choices.view(hidden_states.shape[0], self.num_group, -1)
        grouped = choices.topk(2, -1)[0].sum(-1)
        keep = grouped.topk(self.topk_group, -1)[1]
        rejected = torch.ones_like(grouped, dtype=torch.bool).scatter_(1, keep, False)
        choices = choices.masked_fill(rejected[..., None], float("-inf")).flatten(1)
    indices = choices.topk(self.top_k, -1)[1]
    weights = probabilities.gather(1, indices)
    weights = weights / weights.sum(-1, keepdim=True)
    return logits, weights * self.routed_scaling_factor, indices


def forward(
    self,
    input_ids,
    attention_mask=None,
    pixel_values=None,
    image_grid_thw=None,
    mm_token_type_ids=None,
    position_ids=None,
    token_type_ids=None,
):
    """Calibration with native image embeddings and single-step MTP inputs.

    MTP keeps the token-shift/enorm contract. Its conditioning hidden states
    include the image features inserted into the backbone, without rerunning ViT.
    """
    language = self.model.language_model
    embeddings = language.embed_tokens(input_ids)
    if pixel_values is not None:
        vision = self.model.get_image_features(
            pixel_values, image_grid_thw, return_dict=True
        )
        image_embeddings = torch.cat(vision.pooler_output, dim=0).to(embeddings)
        image_mask, _ = self.model.get_placeholder_mask(
            input_ids, inputs_embeds=embeddings, image_features=image_embeddings
        )
        embeddings = embeddings.masked_scatter(image_mask, image_embeddings)
    hidden = (
        embeddings.unsqueeze(2)
        .expand(-1, -1, self.config.text_config.hc_mult, -1)
        .contiguous()
    )
    for layer in language.layers[: self.config.text_config.num_hidden_layers]:
        hidden, _ = layer(hidden, attention_mask=attention_mask)
    for layer in language.layers[self.config.text_config.num_hidden_layers :]:
        hidden = hidden.mean(dim=2)
        # Native calibration disables lm_head.forward by returning meta logits.
        # MTP needs a real prediction; consume its normally onloaded weight.
        logits = torch.nn.functional.linear(
            language.norm(hidden), self.lm_head.weight
        ).float()
        tokens = torch.cat(
            (
                shift_input_ids(input_ids)[:, :-1],
                logits[:, -1].argmax(-1, keepdim=True),
            ),
            -1,
        )
        embedded = layer.enorm(layer.embed_tokens(tokens))
        normalized = layer.hnorm(hidden)
        hidden = layer.eh_proj(torch.cat((embedded, normalized), -1))
        hidden, _ = layer(hidden, attention_mask=attention_mask)
    return hidden


calibration_forward = forward


@contextmanager
def calibration_graph(model):
    """Restore every forward on success or failure; never change serving config."""
    replacements = [(model, calibration_forward)]
    replacements += [
        (module, fixed_index_attention)
        for module in model.modules()
        if isinstance(module, Glm5NextTextAttention)
    ]
    replacements += [
        (module, calibration_linear_attention)
        for module in model.modules()
        if isinstance(module, Glm5NextTextLinearAttention)
    ]
    replacements += [
        (module, calibration_mlp)
        for module in model.modules()
        if isinstance(module, (Glm5NextTextMLP, ExpertMLPWithGate))
    ]
    replacements += [
        (module, calibration_router)
        for module in model.modules()
        if isinstance(module, Glm5NextTextTopkRouter)
    ]
    epsilon_values = [
        (module.input_norm, module.input_norm.eps)
        for module in model.modules()
        if isinstance(module, Glm5NextTextHyperConnection)
    ]
    originals = []
    try:
        for module in model.modules():
            if isinstance(module, Glm5NextTextHyperConnection):
                module.input_norm.eps = module.hc_eps
        for module, forward in replacements:
            local = "forward" in module.__dict__
            with unwrap_offload_forward(module):
                originals.append((module, module.forward.__func__, local))
                module.forward = MethodType(forward, module)
            if hasattr(module, "_original_forward_func"):
                # Native tracing unwraps functools metadata as well as the
                # offload dispatch slot. Both must describe the same function.
                module.forward.__func__.__wrapped__ = forward
        yield
    finally:
        for norm, epsilon in epsilon_values:
            norm.eps = epsilon
        for module, original, local in reversed(originals):
            with unwrap_offload_forward(module):
                module.forward = MethodType(original, module)
            if hasattr(module, "_original_forward_func"):
                module.forward.__func__.__wrapped__ = original
            if not local and not hasattr(module, "_original_forward_func"):
                module.__dict__.pop("forward", None)


@dataclass(frozen=True)
class ParameterRef:
    owner: nn.Module
    key: str


@dataclass(frozen=True)
class SplitNormFusion:
    norm: tuple[str, str]
    consumers: tuple[str, ...]


def parameter_ref(model, path):
    """Resolve a normal weight or an actual bare Parameter without wrapping it."""
    try:
        module = model.get_submodule(path)
    except AttributeError:
        stem, _, key = path.rpartition(".")
        module = model.get_submodule(stem)
    else:
        key = "weight"
    if key not in module._parameters:
        raise ValueError(f"Missing GLM53 transform parameter: {path}")
    value = getattr(module, key)
    if value is None or not value.is_floating_point():
        raise ValueError(f"Expected floating parameter: {path}")
    if value.is_meta and not isinstance(module._parameters, OffloadCache):
        raise ValueError(f"Unbacked meta parameter: {path}")
    return ParameterRef(module, key)


def build_glm53_plans(model):
    """Validate the full backbone before any norm/rotation parameter is changed."""
    if is_distributed():
        raise ValueError("This GLM53 example adapter is single-process")
    config = model.config.get_text_config()

    nextn = mtp_count(config)
    if config.qk_rope_head_dim != 0:
        raise ValueError("This GLM53 adapter requires the legal NoPE geometry")
    prefix = "model.language_model"
    layers = model.get_submodule(f"{prefix}.layers")
    if len(layers) != config.num_hidden_layers + nextn:
        raise ValueError("Unexpected decoder count")
    hidden, query, kv = config.hidden_size, config.q_lora_rank, config.kv_lora_rank
    value, key, heads = (
        config.v_head_dim,
        config.qk_nope_head_dim,
        config.num_attention_heads,
    )
    spaces = (
        RotationSpace("rot", hidden),
        RotationSpace("rot_b_proj", query, shifted=True),
        RotationSpace("rot_uv", value),
        RotationSpace("rot_kv_b_proj", kv),
    )
    sizes = {space.name: space.size for space in spaces}
    rotations, fusions, smoothing = [], [], []

    def weight(path, inputs=None, outputs=None):
        ref = parameter_ref(model, path)
        tensor = getattr(ref.owner, ref.key)
        if tensor.ndim != 2 or tensor.layout != torch.strided:
            raise ValueError(f"Expected dense 2D projection: {path}")
        if (inputs is not None and tensor.shape[1] != inputs) or (
            outputs is not None and tensor.shape[0] != outputs
        ):
            raise ValueError(f"Incompatible GLM53 projection geometry: {path}")
        return tensor

    def rotate(path, space, axis, stride=None, offset=0):
        tensor = weight(path)
        size = sizes[space]
        stride = size if stride is None else stride
        if tensor.shape[axis] % stride or offset + size > stride:
            raise ValueError(f"Invalid rotation segment: {path}")
        rotations.append(WeightRotation(path, space, axis, stride, offset))

    def fuse(path, consumers, width, *, smooth=False):
        norm = model.get_submodule(path)
        if type(norm).__name__ != "Glm5NextTextRMSNorm":
            raise ValueError(f"Expected ordinary GLM53 RMSNorm: {path}")
        if norm.weight.shape != (width,) or getattr(norm, "bias", None) is not None:
            raise ValueError(f"Incompatible norm: {path}")
        for consumer in consumers:
            weight(consumer, inputs=width)
        fusions.append(NormFusion(path, tuple(consumers)))
        if smooth:
            smoothing.append(SmoothMapping("norm-linear", path, tuple(consumers)))

    embedding = f"{prefix}.embed_tokens"
    weight(embedding, inputs=hidden)
    weight("lm_head", inputs=hidden)
    rotate("lm_head", "rot", 1)
    for index, layer in enumerate(layers):
        base = f"{prefix}.layers.{index}"
        attention = f"{base}.self_attn"
        is_mtp = index >= config.num_hidden_layers
        rotate_unfused_gate = None
        if layer.block_type == "linear_attention":
            inputs = [
                f"{attention}.{name}"
                for name in (
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "b_proj",
                    "forget_gate.f_a_proj",
                    "g_a_proj",
                )
            ]
        elif layer.block_type == "indexed_attention":
            qa, qb = f"{attention}.q_a_proj", f"{attention}.q_b_proj"
            kva, kvb = f"{attention}.kv_a_proj_with_mqa", f"{attention}.kv_b_proj"
            weight(qa, hidden, query)
            weight(qb, query, heads * key)
            weight(kva, hidden, kv)
            weight(kvb, kv, heads * (key + value))
            weight(f"{attention}.o_proj", heads * value, hidden)
            inputs, query_consumers = [qa, kva], [qb]
            indexer_types = getattr(config, "indexer_types", ())
            has_indexer = layer.self_attn.indexer is not None and (
                is_mtp
                or index < len(indexer_types)
                and indexer_types[index] != "shared"
            )
            if has_indexer:
                inputs += [
                    f"{attention}.indexer.wk",
                    f"{attention}.indexer.weights_proj",
                ]
                gate = f"{attention}.indexer.index_kpool_compress_gate"
                if config.index_kpool > 1 and getattr(
                    config, "index_kpool_compress", False
                ):
                    inputs.append(gate)
                else:
                    rotate_unfused_gate = gate
                query_consumers.append(f"{attention}.indexer.wq_b")
            fuse(f"{attention}.q_a_layernorm", query_consumers, query, smooth=True)
            fuse(f"{attention}.kv_a_layernorm", [kvb], kv)
            rotate(qa, "rot_b_proj", 0)
            for name in query_consumers:
                rotate(name, "rot_b_proj", 1)
            rotate(kva, "rot_kv_b_proj", 0)
            rotate(kvb, "rot_kv_b_proj", 1)
            rotate(kvb, "rot_uv", 0, key + value, key)
            rotate(f"{attention}.o_proj", "rot_uv", 1)
        else:
            raise ValueError(f"Unsupported GLM53 attention: {layer.block_type}")
        fuse(f"{base}.input_layernorm", inputs, hidden, smooth=True)
        for name in inputs:
            rotate(name, "rot", 1)
        if rotate_unfused_gate:
            rotate(rotate_unfused_gate, "rot", 1)
        weight(f"{attention}.o_proj", outputs=hidden)
        rotate(f"{attention}.o_proj", "rot", 0)
        for connection in () if is_mtp else ("attn_hc", "ffn_hc"):
            weight(f"{base}.{connection}.fn", inputs=hidden * config.hc_mult)
            rotate(f"{base}.{connection}.fn", "rot", 1)
        mlp = f"{base}.mlp"
        mlp_type = "sparse" if is_mtp else config.mlp_layer_types[index]
        if mlp_type == "dense":
            experts = [mlp]
            consumers = []
        elif mlp_type == "sparse":
            experts = [f"{mlp}.experts.{i}" for i in range(config.n_routed_experts)]
            experts.append(f"{mlp}.shared_experts")
            consumers = [f"{mlp}.gate"]
        else:
            raise ValueError("Unsupported MLP type")
        for expert in experts:
            consumers += [f"{expert}.gate_proj", f"{expert}.up_proj"]
            weight(f"{expert}.down_proj", outputs=hidden)
            rotate(f"{expert}.down_proj", "rot", 0)
        fuse(f"{base}.post_attention_layernorm", consumers, hidden)
        for name in consumers:
            rotate(name, "rot", 1)
        if is_mtp:
            for name in ("enorm", "hnorm"):
                norm = model.get_submodule(f"{base}.{name}")
                if type(
                    norm
                ).__name__ != "Glm5NextTextRMSNorm" or norm.weight.shape != (hidden,):
                    raise ValueError(f"Incompatible MTP norm: {base}.{name}")
            weight(f"{base}.eh_proj", 2 * hidden, hidden)
            fusions.append(
                SplitNormFusion(
                    (f"{base}.enorm", f"{base}.hnorm"), (f"{base}.eh_proj",)
                )
            )
            fuse(f"{base}.shared_head.norm", [f"{base}.shared_head.head"], hidden)
            weight(f"{base}.embed_tokens", inputs=hidden)
            rotate(f"{base}.embed_tokens", "rot", 1)
            rotate(f"{base}.eh_proj", "rot", 1)
            rotate(f"{base}.eh_proj", "rot", 0)
            rotate(f"{base}.shared_head.head", "rot", 1)
    fuse(f"{prefix}.norm", ["lm_head"], hidden)
    # The visual tower stays unquantized. Its final output must nevertheless
    # enter the same residual basis as the rotated text embeddings.
    merger = "model.visual.merger.down_proj"
    weight(merger, outputs=hidden)
    rotate(merger, "rot", 0)
    # Keep reference phase order, including low-precision writeback between
    # spaces: hidden -> query latent -> per-head value -> KV latent.
    order = {space.name: index for index, space in enumerate(spaces)}
    rotations.sort(key=lambda operation: order[operation.space])
    smoothing.sort(
        key=lambda item: (
            int(item.source.split(".layers.")[1].split(".")[0]),
            not item.source.endswith(".input_layernorm"),
        )
    )
    plan = RotationPlan(
        spaces,
        tuple(fusions),
        WeightRotation(embedding, "rot", 1, hidden),
        tuple(rotations),
    )
    targets = {op.target for op in (plan.embedding, *plan.rotations)}
    targets.update(
        name
        for f in fusions
        for name in (f.norm if isinstance(f.norm, tuple) else (f.norm,))
    )
    identities = {}
    for name in sorted(targets):
        ref = parameter_ref(model, name)
        tensor = getattr(ref.owner, ref.key)
        identity = id(tensor)
        if identity in identities:
            raise ValueError(f"Untie transform targets before loading: {name}")
        identities[identity] = name
        if getattr(ref.owner, "quantization_scheme", None) is not None:
            raise ValueError("Run preprocessing before quantization")
    return plan, tuple(smoothing)


@torch.no_grad()
def _multiply_parameter(model, path, factor):
    ref = parameter_ref(model, path)
    with align_module_device(ref.owner):
        tensor = getattr(ref.owner, ref.key)
        updated = (tensor.float() * factor.to(tensor.device).float()).to(tensor.dtype)
        if not torch.isfinite(updated).all():
            raise ValueError(f"Nonfinite transformed parameter: {path}")
        update_offload_parameter(ref.owner, ref.key, updated)


@torch.no_grad()
def streamed_flex_search(cached, weight, chunk_tokens):
    """All-token native grid/proxy with bounded token-by-output temporaries.

    Global moments follow native distributed-search dtype handling. Reduction
    order can differ from the full-tensor reference; this is not bit-exact.
    """
    count = sum(values.shape[0] for values in cached)
    if count < 1 or chunk_tokens < 1:
        raise ValueError("FlexSmooth needs tokens and a positive chunk size")

    def chunks():
        for values in cached:
            for block in values.split(chunk_tokens):
                yield block.to(device=weight.device, dtype=weight.dtype)

    amax = weight.new_zeros(weight.shape[1])
    for block in chunks():
        amax = torch.maximum(amax, block.abs().amax(0))
    if not torch.isfinite(amax).all() or not torch.isfinite(weight).all():
        raise ValueError("Nonfinite FlexSmooth search input")
    if count <= chunk_tokens:
        return search_alpha_beta(torch.cat(tuple(chunks())), weight), amax
    wmax = weight.abs().amax(0)
    accumulation = torch.float64 if weight.dtype == torch.float64 else torch.float32
    numel = count * weight.shape[0]

    def evaluate(alpha, beta):
        scale = amax.pow(alpha) * wmax.pow(-beta)
        quantized_weight = _row_int8(weight * scale)
        moments = torch.zeros(2, device=weight.device, dtype=accumulation)
        for block in chunks():
            golden = block @ weight.T
            reconstructed = _row_int8(block / scale) @ quantized_weight.T
            moments[0] += (
                (reconstructed - golden).abs().square().to(accumulation) / numel
            ).sum()
            moments[1] += (golden.square().to(accumulation) / numel).sum()
        means = moments.to(weight.dtype)
        return (means[0].sqrt() / means[1].sqrt()).item()

    return _search_candidates(evaluate), amax


class Glm53QuaRotModifier(Modifier):
    """Native structured rotations with an example-local GLM53 backbone plan."""

    _plan: RotationPlan | None = PrivateAttr(default=None)
    _matrices: dict = PrivateAttr(default_factory=dict)
    _model: object = PrivateAttr(default=None)
    _applied: bool = PrivateAttr(default=False)
    strict_recipe: bool = False

    @property
    def matrices(self):
        return self._matrices

    def on_initialize(self, state, **kwargs):
        model = state.model
        if getattr(model.config, "quarot_config", None) is not None:
            raise ValueError("Start from original, untransformed BF16 weights")
        with OffloadCache.disable_onloading():
            self._plan, _ = build_glm53_plans(model)
        # Construct every basis before mutation. Native full-dimensional
        # Hadamard and shifted 32-block construction match the imported kernel.
        self._matrices = {
            space.name: make_hadamard_rotation(
                space.size, shifted=space.shifted, seed=1234, dtype=torch.float32
            )
            for space in self._plan.spaces
        }
        self._model = model
        return True

    @torch.no_grad()
    def on_calibration_start(self, state, event, **kwargs):
        model = state.model
        if model is not self._model:
            raise ValueError("QuaRot lifecycle model changed")
        if self._applied:
            return
        metadata = dict(
            status="in_progress",
            topology="glm53_backbone_and_mtp",
            precision="float32",
            seed=1234,
            block_size=None,
            online=False,
            mtp="single-step"
            if getattr(model.config.get_text_config(), "num_nextn_predict_layers", 0)
            else "absent",
        )
        model.config.quarot_config = metadata
        started = perf_counter()
        try:
            if getattr(model.config.get_text_config(), "num_nextn_predict_layers", 0):
                # Restore the original final-norm gain in the rotated basis
                # before serving MTP's hnorm. This is a checkpoint tensor.
                final_norm = model.get_submodule("model.language_model.norm")
                with align_module_device(final_norm):
                    gain = final_norm.weight.detach().float().cpu()
                    basis = self._matrices["rot"].to_dense().cpu()
                    correction = ((basis.T * gain) @ basis).to(final_norm.weight.dtype)
                if hasattr(model, "rot"):
                    raise ValueError("Start from a source without an MTP correction")
                model.rot = nn.Linear(
                    gain.numel(), gain.numel(), bias=False, dtype=correction.dtype
                )
                model.rot.weight = nn.Parameter(correction, requires_grad=False)
                metadata["mtp_input_correction"] = "rot.weight"
            for fusion in self._plan.fusions:
                norms = [
                    model.get_submodule(name)
                    for name in (
                        fusion.norm
                        if isinstance(fusion.norm, tuple)
                        else (fusion.norm,)
                    )
                ]
                gains = []
                for norm in norms:
                    with align_module_device(norm):
                        gains.append(norm.weight.detach().float().cpu().clone())
                gain = torch.cat(gains)
                for name in fusion.consumers:
                    _multiply_parameter(model, name, gain)
                for norm, original in zip(norms, gains):
                    update_offload_parameter(norm, "weight", torch.ones_like(original))
            operations = (self._plan.embedding, *self._plan.rotations)
            for index, op in enumerate(operations, 1):
                ref = parameter_ref(model, op.target)
                with align_module_device(ref.owner):
                    options = dict(
                        axis=op.axis,
                        stride=op.stride,
                        offset=op.offset,
                        precision=torch.float32,
                    )
                    matrix = self._matrices[op.space]
                    if self.strict_recipe:
                        matrix = matrix.to_dense()
                        if op.target.endswith(".eh_proj") and op.axis == 1:
                            matrix = torch.block_diag(matrix, matrix)
                            options["stride"] = matrix.shape[0]
                    updated = rotate_axis(
                        getattr(ref.owner, ref.key), matrix, **options
                    )
                    update_offload_parameter(ref.owner, ref.key, updated)
                    if op.axis == 0 and getattr(ref.owner, "bias", None) is not None:
                        updated = rotate_axis(ref.owner.bias, matrix, **options)
                        update_offload_parameter(ref.owner, "bias", updated)
                if index % 100 == 0 or index == len(operations):
                    logger.info(
                        "GLM53 QuaRot {}/{} ({:.1f}s)",
                        index,
                        len(operations),
                        perf_counter() - started,
                    )
        except Exception:
            metadata["status"] = "failed"
            raise
        metadata["status"] = "applied"
        self._applied = True

    def on_finalize(self, state, **kwargs):
        self._model = None
        if not self._applied:
            raise ValueError("QuaRot did not complete")
        return True


class Glm53FlexSmoothModifier(FlexSmoothModifier):
    """Reuse native collection/search with GLM53 norm-linear consumers."""

    subgraphs: tuple = ("norm-linear",)
    loss_chunk_tokens: int = Field(default=4096, strict=True, gt=0)
    strict_recipe: bool = False

    def _preflight(self, model):
        if self.subgraphs != ("norm-linear",) or self.max_tokens is not None:
            raise ValueError(
                "Reference GLM53 mode requires norm-linear, uncapped tokens"
            )
        if self.alpha is not None or self.beta is not None:
            raise ValueError("Reference GLM53 mode searches both alpha and beta")
        with OffloadCache.disable_onloading():
            return build_glm53_plans(model)[1]

    @torch.no_grad()
    def _smooth(self, model, item):
        first = parameter_ref(model, item.consumers[0])
        device = get_execution_device(first.owner)
        weights = []
        for name in item.consumers:
            ref = parameter_ref(model, name)
            with align_module_device(ref.owner, device):
                weights.append(getattr(ref.owner, ref.key).detach().clone())
        weight = torch.cat(weights)
        del weights
        if self.strict_recipe:
            # Match the reference's full cat/GEMM/mean, including BF16 rounding.
            # Do not silently fall back to chunked moments on OOM.
            activation = torch.cat(
                [
                    value.to(device=weight.device, dtype=weight.dtype)
                    for value in self._cache[item.source]
                ]
            )
            result = search_alpha_beta(activation, weight)
            activation_max = activation.abs().amax(0)
            del activation
        else:
            result, activation_max = streamed_flex_search(
                self._cache[item.source], weight, self.loss_chunk_tokens
            )
        scale = smooth_scale(
            activation_max, weight.abs().amax(0), result.alpha, result.beta
        )
        # The bare kpool gate is updated at its original parameter key. No
        # temporary Linear survives into forward execution or serialization.
        for name in item.consumers:
            _multiply_parameter(model, name, scale)
        _multiply_parameter(model, item.source, scale.reciprocal())
        details = dict(
            alpha=result.alpha,
            beta=result.beta,
            loss=result.loss,
            fallback=None,
            tokens_seen=self._seen[item.source],
            tokens_used=self._used[item.source],
            loss_chunk_tokens=None if self.strict_recipe else self.loss_chunk_tokens,
            search_execution="full-tensor" if self.strict_recipe else "streamed",
            alpha_losses=list(result.alpha_losses),
            beta_losses=list(result.beta_losses),
        )
        model.config.flex_smooth_config["results"][item.source] = {
            key: value
            for key, value in details.items()
            if key not in ("alpha_losses", "beta_losses")
        }
        model.config.flex_smooth_config["results"][item.source][
            "nonfinite_candidates"
        ] = sum(
            not math.isfinite(value)
            for value in (
                *result.alpha_losses,
                *result.beta_losses,
            )
        )
        self._diagnostics[item.source] = {**details, "scale": scale.detach().cpu()}
        self._processed.add(item.source)
        self._cache.pop(item.source, None)
        logger.info(
            "GLM53 FlexSmooth {} alpha={} beta={} tokens={}",
            item.source,
            result.alpha,
            result.beta,
            details["tokens_used"],
        )

    def on_sequential_epoch_end(self, state, event, modules=None, **kwargs):
        model = state.model
        self._check_model(model)
        if not self._collecting:
            return
        members = set(model.modules() if modules is None else modules)
        try:
            for item in self._plan:
                if item.source in self._processed or item.source not in self._cache:
                    continue
                participants = {
                    parameter_ref(model, path).owner for path in item.targets
                }
                if not participants & members:
                    continue
                if not participants <= members:
                    raise ValueError(
                        f"Sequential partition splits GLM53 norm: {item.source}"
                    )
                self._smooth(model, item)
        except Exception:
            self._fail(model)
            raise


@torch.no_grad()
def weight_qparams(weight, bits, method, step=50):
    if (
        weight.ndim != 2
        or weight.numel() == 0
        or weight.dtype not in (torch.float32, torch.bfloat16, torch.float16)
        or bits not in (4, 8)
        or method not in ("minmax", "ssz")
        or step < 1
    ):
        raise ValueError("Expected finite floating 2D INT4/INT8 weight settings")
    if not torch.isfinite(weight).all():
        raise ValueError("Nonfinite source weights")
    upper = 2 ** (bits - 1) - 1
    eps = weight.new_tensor(torch.finfo(torch.float32).eps)
    scale = (weight.abs().amax(1, keepdim=True) / upper).clamp_min(eps)

    def encode(value):
        return (weight / value).round().clamp(-upper - 1, upper).to(torch.int8)

    def mse(codes, value):
        # INT8 -> storage dtype before multiplication is part of the contract.
        reconstructed = (codes.to(value.dtype) * value).float()
        return (weight.float() - reconstructed).abs().square().mean(1, keepdim=True)

    codes = encode(scale)
    if method == "ssz":
        best_error = mse(codes, scale)
        for _ in range(step):
            assignment = codes.to(weight.dtype)
            fitted = (weight * assignment).sum(1, keepdim=True) / (
                assignment.square().sum(1, keepdim=True).clamp_min(1e-30)
            )
            # Zero rows retain the seeded positive scale. Do not accept NaN/Inf
            # into a checkpoint when storage-dtype reductions overflow.
            valid = torch.isfinite(fitted) & (fitted > 0)
            candidate = torch.where(valid, fitted, scale)
            codes = encode(candidate)
            error = mse(codes, candidate)
            gain = best_error - error
            progressing = (gain / best_error.clamp_min(1e-4) >= 1e-10) & (
                gain.abs() >= 1e-10
            )
            if not progressing.any():
                break
            better = valid & (error < best_error)
            scale = torch.where(better, candidate, scale)
            best_error = torch.where(better, error, best_error)
    return scale, encode(scale)


class _StrictWeightObserver(Observer):
    _stats_attrs = ["scale", "zero_point"]
    method = "minmax"

    def update_statistics_from_observed(self, observed):
        if (
            self.base_name != "weight"
            or self.args.strategy != QuantizationStrategy.CHANNEL
            or self.args.type != "int"
            or self.args.num_bits not in (4, 8)
            or not self.args.symmetric
            or self.args.dynamic
        ):
            raise ValueError(
                "Strict observer requires symmetric per-channel INT weights"
            )
        if self.args.observer_kwargs.keys() - {"step"}:
            raise ValueError("Only the SSZ step option is supported")
        self.scale, _ = weight_qparams(
            observed[0, :, 0, :],
            self.args.num_bits,
            self.method,
            self.args.observer_kwargs.get("step", 50),
        )
        self.zero_point = torch.zeros_like(self.scale, dtype=self.args.zp_dtype)

    def get_qparams(self):
        if not self.has_statistics:
            raise ValueError("Observe weights before requesting qparams")
        result = dict(scale=self.scale, zero_point=self.zero_point, global_scale=None)
        self.delete_statistics()
        return result


@Observer.register("glm53_strict_minmax")
class StrictMinMaxObserver(_StrictWeightObserver):
    """Integer symmetric endpoint convention: /127 for INT8."""


@Observer.register("glm53_strict_ssz")
class StrictSSZObserver(_StrictWeightObserver):
    """Storage-dtype least-squares scale fitting with greedy per-row selection."""

    method = "ssz"


def make_config_groups(num_layers):
    if num_layers < 1:
        raise ValueError("num_layers must be positive")
    layers = "(?:" + "|".join(str(i) for i in range(num_layers)) + ")"
    prefix = rf"re:^model\.language_model\.layers\.{layers}\.mlp"
    groups = {}
    for name, bits, suffix in (
        ("routed", 4, r"\.experts\.\d+\.(gate|up|down)_proj$"),
        ("dense", 8, r"\.(gate|up|down)_proj$"),
        ("shared", 8, r"\.shared_experts\.(gate|up|down)_proj$"),
    ):
        groups[name] = dict(
            targets=[prefix + suffix],
            weights=dict(
                num_bits=bits,
                type="int",
                strategy="channel",
                symmetric=True,
                dynamic=False,
                observer="memoryless_minmax",
                actorder=None,
            ),
            input_activations=dict(
                num_bits=8, type="int", strategy="token", symmetric=True, dynamic=True
            ),
            format="pack-quantized" if bits == 4 else "int-quantized",
        )
    return groups


def strict_groups(num_layers, step):
    groups = make_config_groups(num_layers)
    for name, group in groups.items():
        group["weights"]["observer"] = (
            "glm53_strict_ssz" if name == "routed" else "glm53_strict_minmax"
        )
        if name == "routed":
            group["weights"]["observer_kwargs"] = {"step": step}
    return groups


_PROJECTION = re.compile(
    r"^(?:model\.language_model|language_model\.model)\.layers\.(\d+)\.mlp\."
    r"(?:(experts\.\d+|shared_experts)\.)?(gate|up|down)_proj$"
)
_FLOAT = {"BF16", "F16", "F32", "F64"}
AUDIT_CONTRACT_VERSION = 2


def _family(stem):
    kind = _PROJECTION.fullmatch(stem)[2]
    if kind is None:
        return "dense"
    return "shared" if kind == "shared_experts" else "routed"


def _aliases(name, include_mtp=False):
    hf = name.replace("language_model.model.", "model.language_model.", 1)
    result = (hf, hf.replace("model.language_model.", "language_model.model.", 1))
    return (
        (*result, hf.replace("model.language_model.", "model.", 1))
        if include_mtp
        else result
    )


def _matches(name, targets):
    return any(
        re.match(target[3:], name) if target.startswith("re:") else target == name
        for target in targets
    )


def _metadata(folder):
    from safetensors import safe_open

    index_path = folder / "model.safetensors.index.json"
    index = None
    if index_path.exists():
        index = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        shards = sorted({folder / shard for shard in index.values()})
    else:
        shards = sorted(folder.glob("*.safetensors"))
    if not shards:
        raise ValueError("No safetensors checkpoint found")
    tensors = {}
    for shard in shards:
        with safe_open(shard, framework="pt", device="cpu") as handle:
            for name in handle.keys():
                if name in tensors:
                    raise ValueError(f"Duplicate checkpoint key: {name}")
                if index is not None and index.get(name) != shard.name:
                    raise ValueError(f"Index/shard mismatch: {name}")
                view = handle.get_slice(name)
                tensors[name] = (view.get_dtype(), tuple(view.get_shape()))
    if index is not None and set(index) != set(tensors):
        raise ValueError("Safetensors index and shard keys differ")
    return tensors


def _check_scheme(group, bits):
    weight = group.get("weights") or {}
    activation = group.get("input_activations") or {}
    expected_format = "pack-quantized" if bits == 4 else "int-quantized"
    if not (
        group.get("format") == expected_format
        and weight.get("num_bits") == bits
        and weight.get("type") == activation.get("type") == "int"
        and weight.get("strategy") == "channel"
        and weight.get("symmetric", True)
        and not weight.get("dynamic", False)
        and activation.get("num_bits") == 8
        and activation.get("strategy") == "token"
        and activation.get("symmetric", True)
        and activation.get("dynamic") is True
    ):
        raise ValueError(f"Expected per-channel INT{bits}/dynamic-token INT8")


def _projections(tensors, num_layers):
    projections = {}
    for name, metadata in tensors.items():
        stem, _, suffix = name.rpartition(".")
        match = _PROJECTION.fullmatch(stem)
        if match is None:
            if suffix in {
                "weight_packed",
                "weight_shape",
                "weight_scale",
                "weight_scale_inv",
            } or (suffix == "weight" and metadata[0] not in _FLOAT):
                raise ValueError(f"This repair requires MLP-only quantization: {name}")
            continue
        if int(match[1]) >= num_layers:
            if suffix != "weight" or metadata[0] not in _FLOAT:
                raise ValueError(
                    f"This backbone-only recipe requires floating MTP: {name}"
                )
            continue
        if suffix in {"weight", "weight_packed", "weight_shape", "weight_scale"}:
            projections.setdefault(stem, {})[suffix] = metadata
    counts = Counter()
    for stem, entries in projections.items():
        family = _family(stem)
        dtype = "I32" if family == "routed" else "I8"
        data_key = "weight_packed" if family == "routed" else "weight"
        data = entries.get(data_key)
        scale = entries.get("weight_scale")
        if data is None or data[0] != dtype or len(data[1]) != 2:
            raise ValueError(f"Missing/invalid {dtype} {data_key}: {stem}")
        if scale is None or scale[0] not in _FLOAT or scale[1] != (data[1][0], 1):
            raise ValueError(f"Missing/invalid per-channel weight_scale: {stem}")
        if family == "routed" and (
            entries.get("weight_shape") != ("I64", (2,)) or "weight" in entries
        ):
            raise ValueError(
                f"Expected packed-only routed weights with shape metadata: {stem}"
            )
        counts[family] += 1
    if not projections or not counts["routed"]:
        raise ValueError("No backbone routed packed projections found")
    return projections, counts


def _repair_groups(quantization, projections, num_layers, include_mtp=False):
    old_groups = list(quantization["config_groups"].values())
    layers = "(?:" + "|".join(map(str, range(num_layers))) + ")"
    namespaces = r"model\.language_model|language_model\.model"
    if include_mtp:
        namespaces += r"|model"
    prefix = rf"re:^(?:{namespaces})\.layers\.{layers}\.mlp"
    result = {}
    for family, bits, suffix in (
        ("dense", 8, r"\.(gate|up|down)_proj$"),
        ("routed", 4, r"\.experts\.\d+\.(gate|up|down)_proj$"),
        ("shared", 8, r"\.shared_experts\.(gate|up|down)_proj$"),
    ):
        candidates = [
            g for g in old_groups if (g.get("weights") or {}).get("num_bits") == bits
        ]
        family_stems = [stem for stem in projections if _family(stem) == family]
        matched = [
            g
            for g in candidates
            if any(
                _matches(alias, g["targets"])
                for stem in family_stems
                for alias in _aliases(stem)
            )
        ]
        candidates = matched or candidates
        payloads = {
            json.dumps({k: v for k, v in g.items() if k != "targets"}, sort_keys=True)
            for g in candidates
        }
        if len(payloads) != 1:
            raise ValueError(f"Cannot infer an unambiguous {family} scheme")
        group = copy.deepcopy(candidates[0])
        _check_scheme(group, bits)
        group["targets"] = [prefix + suffix]
        result[family] = group
    return result


def audit_config(folder, *, repair=False, include_mtp=False):
    """Check header dtype/scale and HF/runtime target coverage; optionally fix config.

    No weight values are read or written. This does not verify NPU kernels,
    INT4 code ordering, numeric scale values or task accuracy.
    """
    folder = Path(folder)
    path = folder / "config.json"
    original = path.read_bytes()
    config = json.loads(original)
    owner = config if "quantization_config" in config else config.get("text_config", {})
    quantization = owner.get("quantization_config")
    if not quantization or quantization.get("quant_method") != "compressed-tensors":
        raise ValueError("Expected compressed-tensors quantization_config")
    if "quantization_config" in config and "quantization_config" in config.get(
        "text_config", {}
    ):
        raise ValueError("Duplicate top-level/text_config quantization_config")
    if quantization.get("format") != "mixed-precision":
        raise ValueError("Expected mixed-precision checkpoint")
    text = config.get("text_config", config)
    num_layers = text.get("num_hidden_layers", 0)
    if not isinstance(num_layers, int) or num_layers < 1:
        raise ValueError("Missing positive num_hidden_layers")
    if include_mtp:
        nextn = text.get("num_nextn_predict_layers", 0) or 0
        if nextn not in (0, 1):
            raise ValueError("Expected at most one next-token predictor")
        num_layers += nextn
    tensors = _metadata(folder)
    projections, counts = _projections(tensors, num_layers)
    if repair:
        quantization["config_groups"] = _repair_groups(
            quantization, projections, num_layers, include_mtp
        )
    groups = list(quantization["config_groups"].values())
    for name in tensors:
        stem, _, suffix = name.rpartition(".")
        match = _PROJECTION.fullmatch(stem)
        if match and int(match[1]) >= num_layers and suffix == "weight":
            for alias in _aliases(stem):
                if not _matches(alias, quantization.get("ignore", [])) and any(
                    _matches(alias, group["targets"]) for group in groups
                ):
                    raise ValueError(f"Floating MTP projection is targeted: {alias}")
    for stem in projections:
        bits = 4 if ".experts." in stem else 8
        for alias in _aliases(stem, include_mtp):
            if _matches(alias, quantization.get("ignore", [])):
                raise ValueError(f"Quantized checkpoint projection is ignored: {alias}")
            matched = [g for g in groups if _matches(alias, g["targets"])]
            if len(matched) != 1:
                raise ValueError(
                    f"Expected one target match, got {len(matched)}: {alias}"
                )
            _check_scheme(matched[0], bits)
    changed = repair and json.loads(original) != config
    backup = None
    if changed:
        if path.read_bytes() != original:
            raise ValueError(
                "config.json changed during the audit; retry on the new config"
            )
        original_mode = stat.S_IMODE(path.stat().st_mode)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        backup = path.with_name(f"config.json.bak_ct_metadata.{stamp}")
        with backup.open("xb") as handle:
            handle.write(original)
        fd, temporary = tempfile.mkstemp(prefix="config-", suffix=".json", dir=folder)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(config, handle, indent=2, ensure_ascii=False)
                handle.write("\n")
            os.chmod(temporary, original_mode)
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
    return dict(
        projections=dict(counts),
        projection_names_sha256=hashlib.sha256(
            "\n".join(sorted(_aliases(stem)[0] for stem in projections)).encode()
        ).hexdigest(),
        hf_and_vllm_targets="passed",
        changed=changed,
        backup=str(backup) if backup else None,
    )


def read_raw_calibration(path, limit=None):
    """reference-compatible raw strings, original file order, no chat template."""
    text = path.read_text(encoding="utf-8")
    records = (
        json.loads(text)
        if path.suffix.lower() == ".json"
        else [json.loads(line) for line in text.splitlines() if line.strip()]
    )
    if isinstance(records, list):
        records = [
            record.get("inputs_pretokenized", record)
            if isinstance(record, dict)
            else record
            for record in records
        ]
    if (
        not isinstance(records, list)
        or not records
        or any(not isinstance(record, str) or not record.strip() for record in records)
    ):
        raise ValueError("Raw calibration must contain nonempty JSON strings")
    return records if limit is None else records[:limit]


def raw_dataloader(records, tokenizer, max_seq_length):
    from torch.utils.data import DataLoader, Dataset

    class RawDataset(Dataset):
        def __len__(self):
            return len(records)

        def __getitem__(self, index):
            encoded = dict(tokenizer(records[index], return_tensors="pt", padding=True))
            if encoded["input_ids"].shape[-1] > max_seq_length:
                raise ValueError(
                    f"Raw calibration record {index + 1} exceeds length limit"
                )
            return encoded

    return DataLoader(RawDataset(), batch_size=None, num_workers=0)


def preprocess(
    model, processor, loader, *, loss_chunk_tokens=4096, reference_graph=False
):
    """Separate lifecycles guarantee collection uses the rotated model."""
    from contextlib import nullcontext

    from llmcompressor import oneshot

    build_glm53_plans(model)  # complete geometry check before the first mutation
    rotation = Glm53QuaRotModifier(strict_recipe=True)
    started = perf_counter()
    oneshot(
        model=model,
        processor=processor,
        recipe=rotation,
        pipeline="datafree",
        tie_word_embeddings=False,
    )
    timings = {"quarot_seconds": perf_counter() - started}
    matrices = {
        name: matrix.to_dense().cpu() for name, matrix in rotation.matrices.items()
    }
    smoothing = Glm53FlexSmoothModifier(
        loss_chunk_tokens=loss_chunk_tokens, strict_recipe=True
    )
    started = perf_counter()
    with calibration_graph(model) if reference_graph else nullcontext():
        oneshot(
            model=model,
            processor=processor,
            recipe=smoothing,
            dataset=loader,
            pipeline="sequential",
            sequential_targets=[
                "Glm5NextTextDecoderLayer",
                "Glm53MTPDecoder",
                "Glm5NextVisionBlock",
                "Glm5NextVisionPatchMerger",
            ],
            sequential_targets_per_subgraph=1,
            sequential_offload_device="cpu",
            # Preserve the outputs captured before the smoothing writeback.
            propagate_error=False,
            moe_calibrate_all_experts=not reference_graph,
            tie_word_embeddings=False,
        )
    timings["flex_smooth_seconds"] = perf_counter() - started
    return matrices, smoothing.diagnostics, timings


def _json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def quantized_modules(model, groups):
    import torch

    patterns = [re.compile(t[3:]) for g in groups.values() for t in g["targets"]]
    modules = {
        name: module
        for name, module in model.named_modules()
        if any(p.fullmatch(name) for p in patterns)
    }
    if not modules or not any(".experts." in name for name in modules):
        raise ValueError("No linearized GLM backbone experts matched the recipe")
    if any(not isinstance(module, torch.nn.Linear) for module in modules.values()):
        raise ValueError("Quantized targets must be per-expert 2D Linear modules")
    return modules


def load_records(path, num_samples, seed, allow_text_only=False):
    records = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        record = json.loads(line)
        messages = record.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError(f"Line {line_number}: expected non-empty messages")
        has_image = False
        for message in messages:
            content = message.get("content")
            if isinstance(content, str):
                continue
            if not isinstance(content, list) or not content:
                raise ValueError(f"Line {line_number}: invalid message content")
            for block in content:
                if block.get("type") == "image":
                    has_image = True
                    image = block.get("image")
                    if not isinstance(image, str) or not image:
                        raise ValueError(f"Line {line_number}: image path is required")
                    if "://" not in image and not image.startswith("data:"):
                        image_path = Path(image)
                        if not image_path.is_absolute():
                            image_path = path.parent / image_path
                        if not image_path.is_file():
                            raise ValueError(f"Missing calibration image: {image_path}")
                        block["image"] = str(image_path.resolve())
                elif block.get("type") != "text":
                    raise ValueError(
                        "Use HF text/image content blocks for this example"
                    )
        records.append((messages, has_image, line_number))
    if not records:
        raise ValueError("Calibration JSONL is empty")
    random.Random(seed).shuffle(records)
    records = records[:num_samples]
    modalities = {item[1] for item in records}
    if len(modalities) != 1:
        raise ValueError(
            "Use an all-image or all-text calibration file: mixed forward branches "
            "are not safe with a single sequential trace"
        )
    if modalities == {False} and not allow_text_only:
        raise ValueError(
            "MMMU calibration needs images; use --allow-text-only for probes"
        )
    return records


def make_dataloader(records, processor, max_seq_length):
    import torch
    from torch.utils.data import DataLoader, Dataset

    class CalibrationDataset(Dataset):
        def __len__(self):
            return len(records)

        def __getitem__(self, index):
            messages, _, line = records[index]
            encoded = dict(
                processor.apply_chat_template(
                    messages,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                    add_generation_prompt=False,
                    truncation=False,
                )
            )
            if encoded["input_ids"].shape[-1] > max_seq_length:
                raise ValueError(
                    f"Line {line} exceeds --max-seq-length; shorten the sample or "
                    "adjust image resolution. Do not slice image token sequences."
                )
            if not all(isinstance(value, torch.Tensor) for value in encoded.values()):
                raise ValueError("Processor must return tensor-only model inputs")
            if records[index][1] and not (
                "pixel_values" in encoded and "image_grid_thw" in encoded
            ):
                raise ValueError("Image sample lost pixel_values/image_grid_thw")
            return encoded

    # Each processor result already includes the text batch dimension and packed
    # image/grid structure. Do not stack or squeeze these tensors again.
    return DataLoader(CalibrationDataset(), batch_size=None, num_workers=0)


def make_ssz_groups(num_layers, step):
    groups = make_config_groups(num_layers)
    groups["routed"]["weights"].update(observer="ssz", observer_kwargs={"step": step})
    return groups


def expected_mlp_projections(config, *, include_mtp=False):
    """Derive the complete backbone scope independently of regex matching."""
    text = config.get("text_config", config)
    if not isinstance(text, dict):
        raise ValueError("Expected a GLM text config")
    layers = text.get("num_hidden_layers")
    types = text.get("mlp_layer_types")
    if (
        not isinstance(layers, int)
        or isinstance(layers, bool)
        or layers < 1
        or not isinstance(types, (list, tuple))
        or len(types) != layers
        or any(kind not in ("dense", "sparse") for kind in types)
    ):
        raise ValueError("Expected one dense/sparse mlp_layer_types entry per layer")
    experts, shared = text.get("n_routed_experts"), text.get("n_shared_experts")
    if include_mtp:
        from types import SimpleNamespace

        types = [*types, *(["sparse"] * mtp_count(SimpleNamespace(**text)))]
    if "sparse" in types and any(
        not isinstance(value, int) or isinstance(value, bool) or value < 1
        for value in (experts, shared)
    ):
        raise ValueError("Sparse GLM layers require positive routed/shared counts")
    expected = {}
    for index, kind in enumerate(types):
        prefix = f"model.language_model.layers.{index}.mlp"
        stems = (
            [(prefix, "dense")]
            if kind == "dense"
            else [
                *[(f"{prefix}.experts.{i}", "routed") for i in range(experts)],
                (f"{prefix}.shared_experts", "shared"),
            ]
        )
        for stem, family in stems:
            for projection in ("gate", "up", "down"):
                expected[f"{stem}.{projection}_proj"] = family
    return expected


def build_modifiers(groups, step):
    from llmcompressor.modifiers.quantization import QuantizationModifier, SSZModifier

    return {
        family: SSZModifier(config_groups={family: groups[family]}, step=step)
        if family == "routed"
        else QuantizationModifier(config_groups={family: groups[family]})
        for family in ("dense", "routed", "shared")
    }


def prepare_generation_config(config):
    # Preserve GLM sampling fields while making strict save validation succeed.
    if (
        config.top_p is not None or config.temperature is not None
    ) and not config.do_sample:
        config.do_sample = True
    config.validate(strict=True)


def environment_report():
    versions = {}
    for package in (
        "llmcompressor",
        "compressed-tensors",
        "transformers",
        "torch",
        "torch-npu",
        "torchvision",
    ):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return dict(
        python=sys.version,
        packages=versions,
        imported_modules={
            name: str(importlib.import_module(name).__file__)
            for name in ("llmcompressor", "compressed_tensors", "transformers", "torch")
        },
    )


def validate_export(output, scope, *, repair=False, include_mtp=False):
    audit = audit_config(output, repair=repair, include_mtp=include_mtp)
    if (
        any(
            audit["projections"].get(name, 0) != count
            for name, count in scope["projection_counts"].items()
        )
        or audit.get("projection_names_sha256") != scope["projection_names_sha256"]
    ):
        raise ValueError("Exported MLP scope differs from the validated source scope")
    return audit


def quantize_mlp(model, processor, step=50, *, strict_recipe=False, include_mtp=False):
    """Apply the YAML's three weight quantizers through native data-free oneshot."""
    from compressed_tensors.offload import OffloadCache

    from llmcompressor import oneshot

    if step < 1:
        raise ValueError("step must be positive")
    if any(getattr(m, "quantization_scheme", None) for m in model.modules()):
        raise ValueError("Start from an unquantized floating model")
    config = model.config.get_text_config()
    count = config.num_hidden_layers
    if include_mtp:
        count += mtp_count(config)
    groups = make_ssz_groups(count, step)
    if strict_recipe:
        groups = strict_groups(count, step)
    expected = expected_mlp_projections(model.config.to_dict(), include_mtp=include_mtp)
    modules = quantized_modules(model, groups)
    missing, extra = (
        sorted(expected.keys() - modules.keys()),
        sorted(modules.keys() - expected.keys()),
    )
    if missing or extra:
        raise ValueError(
            f"Incomplete MLP scope: missing={missing[:5]}, extra={extra[:5]}"
        )
    with OffloadCache.disable_onloading():
        for name, module in modules.items():
            if module.weight.ndim != 2 or not module.weight.is_floating_point():
                raise ValueError(f"Expected floating 2D source projection: {name}")
    counts = {name: 0 for name in groups}
    for name in modules:
        family = (
            "routed"
            if ".experts." in name
            else "shared"
            if ".shared_experts." in name
            else "dense"
        )
        counts[family] += 1
    timings = {}
    if strict_recipe:
        from llmcompressor.modifiers.quantization import QuantizationModifier

        modifiers = {
            family: QuantizationModifier(config_groups={family: groups[family]})
            for family in groups
        }
    else:
        modifiers = build_modifiers(groups, step)
    model.eval()
    for family in ("dense", "routed", "shared"):
        if not counts[family]:
            timings[family] = 0.0
            continue
        started = perf_counter()
        print(f"Starting {family}: {counts[family]} projections", flush=True)
        oneshot(
            model=model,
            processor=processor,
            recipe=modifiers[family],
            pipeline="datafree",
            tie_word_embeddings=False,
        )
        timings[family] = perf_counter() - started
        print(f"Finished {family}: {timings[family]:.1f}s", flush=True)
    return dict(
        projection_counts=counts,
        quantization_seconds=timings,
        projection_names_sha256=hashlib.sha256(
            "\n".join(sorted(expected)).encode()
        ).hexdigest(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--save-dir", type=Path)
    parser.add_argument("--offload-dir", type=Path)
    parser.add_argument("--calibration-file", type=Path)
    parser.add_argument(
        "--calibration-format",
        choices=("raw", "messages"),
        default="raw",
        help="raw strings, or image-bearing messages through AutoProcessor",
    )
    parser.add_argument("--num-calibration-samples", type=int)
    parser.add_argument("--max-seq-length", type=int, default=4096)
    parser.add_argument("--step", type=int, default=50)
    parser.add_argument(
        "--flex-loss-chunk-tokens",
        type=int,
        help="Deprecated: the strict recipe uses full-tensor search",
    )
    parser.add_argument("--device", choices=("cpu", "npu:0"), default="npu:0")
    parser.add_argument("--linearize-after-load", action="store_true")
    parser.add_argument("--disable-mtp", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument(
        "--calibration-check-only",
        action="store_true",
        help="Validate processor inputs and lengths, without loading model weights",
    )
    args = parser.parse_args()
    if args.flex_loss_chunk_tokens is not None:
        parser.error(
            "Strict recipe requires full-tensor search; omit --flex-loss-chunk-tokens"
        )
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        parser.error("This example is single-process")
    if (
        args.step < 1
        or args.max_seq_length < 1
        or (
            args.num_calibration_samples is not None
            and args.num_calibration_samples < 1
        )
    ):
        parser.error("step, length and sample limit must be positive")
    source = args.model.resolve()
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    text_config = config.get("text_config", config)
    for owner in (config, text_config):
        if any(
            owner.get(key) is not None
            for key in (
                "quantization_config",
                "quarot_config",
                "flex_smooth_config",
            )
        ):
            parser.error("Start from original, unquantized and untransformed BF16")
    mtp = text_config.get("num_nextn_predict_layers", 0) or 0
    if mtp not in (0, 1):
        parser.error("Only a single next-token predictor is supported")
    if mtp and args.disable_mtp:
        parser.error("The complete recipe includes MTP; omit --disable-mtp")

    expected_mlp_projections(config, include_mtp=True)
    if args.plan_only:
        print(
            json.dumps(
                dict(
                    stages=[
                        "offline_quarot",
                        "flex_smooth_quant:norm-linear:auto-alpha-beta",
                        "dense:minmax:W8A8",
                        "routed:ssz:W4A8",
                        "shared:minmax:W8A8",
                    ],
                    rotation_seed=1234,
                    rotation_precision="float32",
                    block_size=None,
                    online=False,
                    down_proj_online_layers=[],
                    config_groups=strict_groups(
                        text_config["num_hidden_layers"] + mtp, args.step
                    ),
                    calibration_protocol=(
                        "image messages -> processor chat template"
                        if args.calibration_format == "messages"
                        else "raw strings -> tokenizer; no chat template"
                    ),
                    full_reference_recipe=False,
                    alignment_scope="backbone and single-step MTP",
                    numeric_contract=(
                        "reference data-free weight kernels; "
                        "full-tensor Flex; dense rotations"
                    ),
                    mtp="single-step" if mtp else "absent",
                ),
                indent=2,
            )
        )
        return
    if not args.save_dir or not args.calibration_file:
        parser.error("--save-dir and --calibration-file are required")
    if args.calibration_format == "messages":
        records = load_records(
            args.calibration_file, args.num_calibration_samples or 2**63 - 1, 42
        )
    else:
        records = read_raw_calibration(
            args.calibration_file, args.num_calibration_samples
        )
    if (
        args.num_calibration_samples is not None
        and len(records) != args.num_calibration_samples
    ):
        parser.error(
            "Calibration file has fewer records than --num-calibration-samples"
        )
    output = args.save_dir.resolve()
    offload = (args.offload_dir or output.with_name(output.name + "-offload")).resolve()
    folders = (source, output, offload)
    for index, left in enumerate(folders):
        for right in folders[index + 1 :]:
            if left.is_relative_to(right) or right.is_relative_to(left):
                parser.error("Keep source/output/offload directories separate")
    for folder in (output, offload):
        if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
            parser.error(f"Use a fresh empty output/offload directory: {folder}")

    import torch
    from safetensors.torch import save_file
    from transformers import AutoProcessor, GenerationConfig, set_seed

    if args.device.startswith("npu"):
        import torch_npu  # noqa: F401

        torch.npu.set_device(args.device)
    elif torch.accelerator.is_available():
        parser.error(
            "CPU mode requires accelerators hidden; avoid implicit device selection"
        )

    if (source / "generation_config.json").exists():
        prepare_generation_config(GenerationConfig.from_pretrained(source))
    set_seed(42)
    processor = AutoProcessor.from_pretrained(source)
    tokenizer = getattr(processor, "tokenizer", processor)
    if args.calibration_format == "messages":
        loader = make_dataloader(records, processor, args.max_seq_length)
    else:
        loader = raw_dataloader(records, tokenizer, args.max_seq_length)
    # Validate all input lengths/tokenization before modifying model weights.
    token_hash = hashlib.sha256()
    inputs_hash = hashlib.sha256()
    token_count = 0
    lengths = []
    for batch in loader:
        token_count += batch["input_ids"].numel()
        lengths.append(batch["input_ids"].shape[-1])
        for key in ("input_ids", "attention_mask"):
            token_hash.update(key.encode())
            token_hash.update(batch[key].contiguous().numpy().tobytes())
        for key, tensor in sorted(batch.items()):
            inputs_hash.update(f"{key}:{tensor.dtype}:{tuple(tensor.shape)}".encode())
            inputs_hash.update(tensor.contiguous().view(torch.uint8).numpy().tobytes())
    calibration = dict(
        file=str(args.calibration_file.resolve()),
        sha256=hashlib.sha256(args.calibration_file.read_bytes()).hexdigest(),
        samples=len(records),
        format=args.calibration_format,
        image_samples=sum(record[1] for record in records)
        if args.calibration_format == "messages"
        else 0,
        selected_lines=[record[2] for record in records]
        if args.calibration_format == "messages"
        else None,
        total_input_tokens=token_count,
        min_input_tokens=min(lengths),
        max_input_tokens=max(lengths),
        max_seq_length=args.max_seq_length,
        input_ids_and_mask_sha256=token_hash.hexdigest(),
        all_model_inputs_sha256=inputs_hash.hexdigest(),
        protocol="image messages; processor chat template; seed-42 shuffle"
        if args.calibration_format == "messages"
        else "raw strings; tokenizer; original order; no template",
        raw_texts_sha256=hashlib.sha256(
            json.dumps(records, ensure_ascii=False).encode()
        ).hexdigest()
        if args.calibration_format == "raw"
        else None,
    )
    if args.calibration_check_only:
        print(
            json.dumps(
                dict(calibration_check="passed", calibration=calibration), indent=2
            )
        )
        return
    offload.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    model = load_recipe_model(
        source,
        torch.bfloat16,
        linearize_after_load=args.linearize_after_load,
        offload_folder=str(offload),
        device_map={"": "cpu"} if args.device == "cpu" else "auto_offload",
    )
    load_seconds = perf_counter() - started
    prepare_generation_config(model.generation_config)
    model.eval()
    model.config.get_text_config().use_cache = False
    matrices, diagnostics, timings = preprocess(
        model, processor, loader, reference_graph=True
    )
    result = quantize_mlp(
        model, processor, args.step, strict_recipe=True, include_mtp=True
    )
    started = perf_counter()
    model.save_pretrained(output, save_compressed=True, max_shard_size="4GB")
    exported_config = json.loads((output / "config.json").read_text(encoding="utf-8"))
    exported_config["architectures"] = ["Glm5NextForConditionalGeneration"]
    if mtp:
        exported_config["quantization_config"]["is_rot_used"] = True
    (output / "config.json").write_text(
        json.dumps(exported_config, indent=2) + "\n", encoding="utf-8"
    )
    audit = validate_export(output, result, repair=True, include_mtp=True)
    processor.save_pretrained(output)
    # These are reproducibility assets, not additional checkpoint model keys.
    # Backbone transforms are fully folded into ordinary weights and norm gains.
    save_file(matrices, output / "glm53_rotation.safetensors")
    scales = {name: details["scale"] for name, details in diagnostics.items()}
    save_file(scales, output / "glm53_flex_scales.safetensors")
    report = dict(
        completion_status="complete",
        full_reference_recipe=False,
        reference_algorithm_contract=args.calibration_format == "raw",
        export_and_serving_differences=[
            "compressed-tensors",
            "runtime dynamic INT8 cache",
        ],
        algorithm_chain_complete=True,
        alignment_scope="GLM53 backbone and single-step MTP",
        calibration_graph=(
            "fixed-index FP32 sparse attention; simplified KDA; "
            "routed-only MoE; single-step MTP"
        )
        if args.calibration_format == "raw"
        else (
            "native image encoder and placeholder insertion; fixed-index sparse "
            "attention; simplified KDA; routed-only MoE; single-step MTP"
        ),
        algorithm="offline QuaRot -> FlexSmooth -> MinMax/SSZ/MinMax",
        numeric_contract=dict(
            weight_qparams="strict symmetric endpoints and storage-dtype fitting",
            minmax_int8_denominator=127,
            ssz="source dtype and convergence, not FP32 replacement",
            flex_search="full-tensor native source-equivalent proxy",
            calibration_propagation="captured outputs before smoothing writeback",
            rotation="seeded Hadamard; dense FP32 application",
            mlp_calibration="unclipped FP32 SiLU/product/down; output in input dtype",
        ),
        calibration_precision_equivalence_verified=False,
        calibration_precision_boundary=(
            "Explicit FP32 down-weight promotion is an example-local compatibility "
            "choice. The reference Python caller passes FP32 activation to a BF16 "
            "Linear without autocast; CPU rejects this mixed dtype. NPU execution "
            "equivalence has not been established."
        ),
        mtp="single-step" if mtp else "absent",
        source_mtp_layers=mtp,
        runtime_cache="dynamic-int8",
        rotation=dict(seed=1234, precision="float32", online=False, block_size=None),
        flex_smooth=dict(
            subgraphs=["norm-linear"],
            max_tokens=None,
            loss_chunk_tokens=args.flex_loss_chunk_tokens,
            propagate_error=False,
            results={
                name: {k: v for k, v in detail.items() if k != "scale"}
                for name, detail in diagnostics.items()
            },
        ),
        calibration=calibration,
        source_model=str(source),
        source_files_sha256={
            name: hashlib.sha256((source / name).read_bytes()).hexdigest()
            for name in (
                "config.json",
                "generation_config.json",
                "model.safetensors.index.json",
            )
            if (source / name).exists()
        },
        source_weight_shards_content_hashed=False,
        environment=environment_report(),
        load_path="linearize-after-load"
        if args.linearize_after_load
        else "load-context",
        load_seconds=load_seconds,
        save_and_audit_seconds=perf_counter() - started,
        export_audit=audit,
        **timings,
        **result,
        script_sha256={
            name: hashlib.sha256(
                Path(__file__).with_name(name).read_bytes()
            ).hexdigest()
            for name in (Path(__file__).name,)
        },
    )
    pending = output / "calibration_report.json.tmp"
    pending.write_text(
        json.dumps(_json_safe(report), indent=2, allow_nan=False), encoding="utf-8"
    )
    pending.replace(output / "calibration_report.json")


if __name__ == "__main__":
    main()
