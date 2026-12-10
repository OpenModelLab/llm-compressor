# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# This file is a part of the vllm-ascend project.
"""DeepSeek-V4.1-Flash W4A8C8(int8): QuaRot + FlexAWQ-SSZ + FlexSmoothQuant.

Calibration runs on the reference implementation shipped with the official
checkpoint because ``transformers`` has no ``deepseek_v41`` model. Import the
submodules explicitly::

    from llmcompressor.modeling.deepseek_v41.pipeline import (
        PipelineOptions,
        run_pipeline,
    )
    from llmcompressor.modeling.deepseek_v41.reference_model import (
        build_reference_model,
        load_calibration_ids,
    )
"""

__all__ = [
    "pipeline",
    "reference_model",
    "reference_ops",
    "smoothing",
    "transforms",
    "export",
]
