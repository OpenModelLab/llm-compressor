# INT W4A8 examples

The GLM-5.3-Flash entrypoint is
`glm53_flash_w4a8c8_quarot_flex_ssz_example.py`. It runs offline QuaRot,
forward-calibrated norm-linear FlexSmooth, dense/shared INT8 MinMax and routed
INT4 SSZ through native `oneshot` and compressed-tensors export. Its calibration
model includes native image embeddings and a single-step MTP predictor.

| File | Responsibility |
| --- | --- |
| `glm53_flash_w4a8c8_quarot_flex_ssz_example.py` | CLI, input processing, scope checks, three quantization phases, generation config guard and export/report orchestration |
| `glm53_flash_calibration.py` | Calibration model, image insertion, MTP construction and loading checks |
| `glm53_flash_preprocessing.py` | GLM topology, offline rotations and FlexSmooth integration |
| `glm53_flash_quantization.py` | Three-group recipe and strict symmetric MinMax/SSZ weight observers |
| `glm53_flash_ct_config.py` | Audit and repair of CT metadata against actual checkpoint tensors |

Keep these five files together. The main entrypoint owns its data and execution
helpers directly and does not import functions from other example entrypoints.
See [the full recipe guide](README_quarot_flex_ssz.md) for calibration contracts,
raw-text comparisons, MTP handling and verification boundaries.

```bash
ASCEND_RT_VISIBLE_DEVICES=10 python \
  examples/quantization_w4a8_int8/glm53_flash_w4a8c8_quarot_flex_ssz_example.py \
  --model /mnt/share/w30015592/models/GLM-5.3-Flash-BF16 \
  --save-dir /mnt/share/w30015592/models/GLM53-CT-QuaRot-Flex-SSZ-vision256-mtp-v1 \
  --offload-dir /mnt/share/w30015592/models/GLM53-CT-QuaRot-Flex-SSZ-vision256-mtp-v1-offload \
  --calibration-file /mnt/share/w30015592/datasets/glm53_calibration_v1/data/vision_256.jsonl \
  --calibration-format messages --num-calibration-samples 256 \
  --max-seq-length 4096 --step 50 --device npu:0
```

Run the same command with `--calibration-check-only` first to validate processor
inputs, image tensors and lengths without loading model weights. Each run needs
fresh output/offload directories and the original unquantized, untransformed
BF16 source. Do not use `--disable-mtp` when the source has an MTP predictor.

The model uses MLP-only weight quantization. Attention, KDA, indexer, router,
vision, mHC and heads remain floating; required offline rotations and smoothing
compensations still update their floating weights. C8 is runtime-dynamic and is
selected independently in the inference backend. Calibration does not generate
offline KV-cache scales. Keep evaluation sampling settings explicit: the saved
GLM generation configuration enables sampling when inherited sampling fields
are present so that Transformers strict save validation succeeds.

The separate `qwen3_6_moe_ssz_example.py` and `repack_ssz_checkpoint.py` tools
remain available for their respective model and integer-storage workflows.
The GLM model-free, AWQ, GPTQ and SSZ-only experiment entrypoints have been
retired. Their still-used helper functions now live in the files listed above.
