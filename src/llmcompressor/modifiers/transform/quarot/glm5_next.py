"""QuaRot lifecycle for the GLM5Next backbone and single-step MTP."""

import torch
from compressed_tensors.offload import (
    OffloadCache,
    align_module_device,
    update_offload_parameter,
)
from pydantic import PrivateAttr
from torch import nn

from llmcompressor.modeling.glm5_next.transforms import (
    _multiply_parameter,
    build_glm53_plans,
    parameter_ref,
)
from llmcompressor.modifiers import Modifier
from llmcompressor.modifiers.transform.quarot.mappings import (
    RotationPlan,
)
from llmcompressor.modifiers.transform.quarot.rotation import (
    make_hadamard_rotation,
    rotate_axis,
)


class Glm53QuaRotModifier(Modifier):
    """Native structured rotations with the GLM53 backbone/MTP topology."""

    _plan: RotationPlan | None = PrivateAttr(default=None)
    _matrices: dict = PrivateAttr(default_factory=dict)
    _model: object = PrivateAttr(default=None)
    _applied: bool = PrivateAttr(default=False)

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
            for op in operations:
                ref = parameter_ref(model, op.target)
                with align_module_device(ref.owner):
                    options = dict(
                        axis=op.axis,
                        stride=op.stride,
                        offset=op.offset,
                        precision=torch.float32,
                    )
                    matrix = self._matrices[op.space]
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
