"""GLM53 checkpoint loading with independent single-step MTP parameters."""

from copy import deepcopy

from compressed_tensors.offload import (
    align_module_device,
    update_offload_parameter,
)
from torch import nn
from transformers import Glm5NextForConditionalGeneration, PreTrainedModel
from transformers.models.glm5_next.modeling_glm5_next import (
    Glm5NextTextAttention,
    Glm5NextTextMoE,
    Glm5NextTextRMSNorm,
)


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

    def prepare_calibration_weights(self):
        """Validate loading and initialize independent MTP embedding/head copies."""
        model = self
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
                    model.get_submodule(owner),
                    key,
                    source_module.weight.detach().clone(),
                )
        prepare_generation_config(model.generation_config)
        return model


def prepare_generation_config(config):
    # Preserve GLM sampling fields while making strict save validation succeed.
    if (
        config.top_p is not None or config.temperature is not None
    ) and not config.do_sample:
        config.do_sample = True
    config.validate(strict=True)
