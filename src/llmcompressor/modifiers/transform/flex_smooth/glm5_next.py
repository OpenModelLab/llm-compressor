"""FlexSmooth lifecycle for GLM5Next norm-linear consumers."""

import torch
from compressed_tensors.offload import (
    OffloadCache,
    align_module_device,
    get_execution_device,
)

from llmcompressor.modeling.glm5_next.transforms import (
    _multiply_parameter,
    build_glm53_plans,
    parameter_ref,
)
from llmcompressor.modifiers.transform.flex_smooth import FlexSmoothModifier
from llmcompressor.modifiers.transform.flex_smooth.search import (
    search_alpha_beta,
    smooth_scale,
)


class Glm53FlexSmoothModifier(FlexSmoothModifier):
    """Reuse native collection/search with GLM53 norm-linear consumers."""

    subgraphs: tuple = ("norm-linear",)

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
        scale = smooth_scale(
            activation_max, weight.abs().amax(0), result.alpha, result.beta
        )
        # The bare kpool gate is updated at its original parameter key. No
        # temporary Linear survives into forward execution or serialization.
        for name in item.consumers:
            _multiply_parameter(model, name, scale)
        _multiply_parameter(model, item.source, scale.reciprocal())
        self._processed.add(item.source)
        self._cache.pop(item.source, None)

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
