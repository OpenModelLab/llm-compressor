"""Tests for ``initialize_observer`` on modules that never run in calibration.

MTP draft layers live outside the traced forward graph. Their weight observer
must therefore be data-free, but a data-free observer chosen by the recipe
(e.g. ``mxfp4_ceil_x``, ``mxfp8_mse_round``) must survive the downgrade so the
draft is quantized with the same algorithm as the backbone.
"""

import pytest
import torch
from compressed_tensors.quantization import preset_name_to_scheme

from llmcompressor.modifiers.quantization.calibration import (
    _DATA_DEPENDENT_WEIGHT_OBSERVERS,
    initialize_observer,
)
from llmcompressor.observers.ceil_x import MXFP4CeilXObserver
from llmcompressor.observers.mse import MemorylessMSEObserver
from llmcompressor.observers.min_max import MemorylessMinMaxObserver
from llmcompressor.observers.mx_round import MXFP8MseRoundObserver


def _linear_with_scheme(observer: str | None, preset: str = "MXFP8") -> torch.nn.Linear:
    """A Linear whose weight scheme carries the requested observer."""
    weights = preset_name_to_scheme(preset, ["Linear"]).weights
    if observer is not None:
        weights = weights.model_copy(update={"observer": observer})
    module = torch.nn.Linear(64, 32)
    module.quantization_scheme = type(
        "Scheme", (), {"weights": weights, "input_activations": None}
    )()
    return module


class TestForceDatafreeKeepsExplicitObservers:
    """``force_datafree`` downgrades only data-dependent observers."""

    @pytest.mark.parametrize(
        ("observer", "preset", "expected_type"),
        [
            ("mxfp4_ceil_x", "MXFP4", MXFP4CeilXObserver),
            ("mxfp8_mse_round", "MXFP8", MXFP8MseRoundObserver),
            ("memoryless_mse", "MXFP8", MemorylessMSEObserver),
            ("memoryless_minmax", "MXFP8", MemorylessMinMaxObserver),
        ],
    )
    def test_data_free_observer_is_kept(self, observer, preset, expected_type):
        """Explicit data-free observers reach the MTP module unchanged."""
        module = _linear_with_scheme(observer, preset)
        initialize_observer(module, "weight", force_datafree=True)
        assert isinstance(module.weight_observer, expected_type)

    @pytest.mark.parametrize("observer", sorted(_DATA_DEPENDENT_WEIGHT_OBSERVERS))
    def test_data_dependent_observer_is_downgraded(self, observer):
        """Observers that need activation statistics fall back to minmax."""
        module = _linear_with_scheme(observer)
        initialize_observer(module, "weight", force_datafree=True)
        assert isinstance(module.weight_observer, MemorylessMinMaxObserver)

    def test_default_observer_is_downgraded(self):
        """No observer configured: the default minmax is data-free anyway."""
        module = _linear_with_scheme(None)
        initialize_observer(module, "weight", force_datafree=True)
        assert isinstance(module.weight_observer, MemorylessMinMaxObserver)

    def test_without_force_datafree_nothing_is_downgraded(self):
        """Backbone modules keep their data-dependent observer."""
        module = _linear_with_scheme("imatrix_mse")
        initialize_observer(module, "weight", force_datafree=False)
        assert not isinstance(module.weight_observer, MemorylessMinMaxObserver)

    def test_data_dependent_set_matches_registry(self):
        """Guard: every registered observer is classified as data-free or not.

        Adding a new activation-dependent observer without listing it here
        would silently keep it on MTP modules, where it cannot work.
        """
        from compressed_tensors.registry import standardize_lookup_name

        from llmcompressor.observers import Observer

        registered = set(Observer.registered_names())
        assert _DATA_DEPENDENT_WEIGHT_OBSERVERS <= registered
        # The known activation-dependent observers must be classified as such.
        assert standardize_lookup_name("imatrix_mse") in _DATA_DEPENDENT_WEIGHT_OBSERVERS
        assert (
            standardize_lookup_name("nvfp4_expanded_imatrix")
            in _DATA_DEPENDENT_WEIGHT_OBSERVERS
        )
        # ``mse`` is rewritten to ``memoryless_mse`` earlier in initialize_observer
        # and is therefore data-free by the time force_datafree is applied.
        assert standardize_lookup_name("mse") not in _DATA_DEPENDENT_WEIGHT_OBSERVERS
