"""GLM5Next transform topology, bare-parameter references and norm consumers."""

from dataclasses import dataclass

import torch
from compressed_tensors.distributed import is_distributed
from compressed_tensors.offload import (
    OffloadCache,
    align_module_device,
    update_offload_parameter,
)
from torch import nn

from llmcompressor.modeling.glm5_next.model import mtp_count
from llmcompressor.modifiers.transform.flex_smooth.mappings import SmoothMapping
from llmcompressor.modifiers.transform.quarot.mappings import (
    NormFusion,
    RotationPlan,
    RotationSpace,
    WeightRotation,
)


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
