"""GLM53 offline QuaRot -> FlexSmooth -> dense/shared MinMax + routed SSZ.

Edit the paths below. Recipe configuration and native oneshot calls stay here;
model adapters handle the calibration graph, MTP and rotation compensation.
"""

from pathlib import Path

import torch
from transformers import AutoProcessor, set_seed

from llmcompressor import oneshot
from llmcompressor.datasets.calibration import calibration_dataloader
from llmcompressor.modeling.glm5_next.calibration import calibration_graph
from llmcompressor.modeling.glm5_next.model import Glm53RecipeModel
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.modifiers.transform.flex_smooth.glm5_next import (
    Glm53FlexSmoothModifier,
)
from llmcompressor.modifiers.transform.quarot.glm5_next import Glm53QuaRotModifier
from llmcompressor.transformers.compression.glm53 import (
    finalize_export,
    validate_source,
)
from llmcompressor.utils import load_context

MODEL_ID = "/mnt/share/models/GLM-5.3-Flash-BF16"
SAVE_DIR = "/mnt/share/models/GLM53-CT-QuaRot-Flex-SSZ-vision256-mtp-v1"
OFFLOAD_DIR = None  # None uses SAVE_DIR + "-offload".
CALIBRATION_FILE = "/mnt/share/datasets/glm53_calibration_v1/data/vision_256.jsonl"
CALIBRATION_FORMAT = "messages"  # "messages" for images; "raw" for text.
NUM_CALIBRATION_SAMPLES = 256
MAX_SEQ_LENGTH = 4096
STEP = 50
DEVICE = "npu:0"


def main():
    if DEVICE.startswith("npu"):
        import torch_npu  # noqa: F401

        torch.npu.set_device(DEVICE)
    set_seed(42)
    offload = Path(OFFLOAD_DIR or SAVE_DIR + "-offload")
    offload.mkdir(parents=True, exist_ok=True)
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    # This calibration model registers MTP before native loading/MoE conversion.
    with load_context(Glm53RecipeModel, load_mtp=False):
        model = Glm53RecipeModel.from_pretrained(
            MODEL_ID,
            dtype=torch.bfloat16,
            offload_folder=str(offload),
            device_map={"": "cpu"} if DEVICE == "cpu" else "auto_offload",
        )
    model.prepare_calibration_weights()
    model.eval()
    model.config.get_text_config().use_cache = False
    calibration = calibration_dataloader(
        CALIBRATION_FILE,
        processor,
        format=CALIBRATION_FORMAT,
        num_samples=NUM_CALIBRATION_SAMPLES,
        max_seq_length=MAX_SEQ_LENGTH,
    )

    # Recipe: layer targets, integer formats and observers are configured here.
    text = model.config.get_text_config()
    num_layers = text.num_hidden_layers + (
        getattr(text, "num_nextn_predict_layers", 0) or 0
    )
    layers = "(?:" + "|".join(map(str, range(num_layers))) + ")"
    prefix = (
        r"re:^(?:model\.language_model|language_model\.model|model)"
        rf"\.layers\.{layers}\.mlp"
    )
    config_groups = {
        name: dict(
            targets=[prefix + suffix],
            weights=dict(
                num_bits=bits,
                type="int",
                strategy="channel",
                symmetric=True,
                dynamic=False,
                actorder=None,
                observer="glm53_strict_ssz" if bits == 4 else "glm53_strict_minmax",
                **({"observer_kwargs": {"step": STEP}} if bits == 4 else {}),
            ),
            input_activations=dict(
                num_bits=8,
                type="int",
                strategy="token",
                symmetric=True,
                dynamic=True,
            ),
            format="pack-quantized" if bits == 4 else "int-quantized",
        )
        for name, bits, suffix in (
            ("routed", 4, r"\.experts\.\d+\.(gate|up|down)_proj$"),
            ("dense", 8, r"\.(gate|up|down)_proj$"),
            ("shared", 8, r"\.shared_experts\.(gate|up|down)_proj$"),
        )
    }
    recipe = {
        "quarot": Glm53QuaRotModifier(),
        "flex_smooth": Glm53FlexSmoothModifier(),
        **{
            name: QuantizationModifier(config_groups={name: config_groups[name]})
            for name in ("dense", "routed", "shared")
        },
    }
    scope = validate_source(model, config_groups)

    # Separate native lifecycles preserve rotation -> collection -> quantization.
    oneshot(
        model=model,
        processor=processor,
        recipe=recipe["quarot"],
        pipeline="datafree",
        tie_word_embeddings=False,
    )
    with calibration_graph(model):
        oneshot(
            model=model,
            processor=processor,
            recipe=recipe["flex_smooth"],
            dataset=calibration,
            pipeline="sequential",
            sequential_targets=[
                "Glm5NextTextDecoderLayer",
                "Glm53MTPDecoder",
                "Glm5NextVisionBlock",
                "Glm5NextVisionPatchMerger",
            ],
            sequential_targets_per_subgraph=1,
            sequential_offload_device="cpu",
            propagate_error=False,
            moe_calibrate_all_experts=False,
            tie_word_embeddings=False,
        )
    for family in ("dense", "routed", "shared"):
        if scope["projection_counts"][family]:
            oneshot(
                model=model,
                processor=processor,
                recipe=recipe[family],
                pipeline="datafree",
                tie_word_embeddings=False,
            )

    model.save_pretrained(SAVE_DIR, save_compressed=True, max_shard_size="4GB")
    finalize_export(Path(SAVE_DIR), scope)
    processor.save_pretrained(SAVE_DIR)


if __name__ == "__main__":
    main()
