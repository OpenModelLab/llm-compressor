# INT W4A8 examples

The GLM-5.3-Flash entrypoint is
`glm53_flash_w4a8c8_quarot_flex_ssz_example.py`. It runs offline QuaRot,
forward-calibrated norm-linear FlexSmooth, dense/shared INT8 MinMax and routed
INT4 SSZ through native `oneshot` and compressed-tensors export. Its calibration
model includes native image embeddings and a single-step MTP predictor.

The example configures paths, loads the model/data and declares the complete
recipe inline: three target regexes, weight/activation formats, observers and
the rotation/smoothing modifiers. It calls native `oneshot` and
`model.save_pretrained` directly; no custom recipe class or entrypoint is used.
See [the full recipe guide](README_quarot_flex_ssz.md) for calibration contracts,
raw-text comparisons, MTP handling and verification boundaries.

Edit the variables at the top of the example: `MODEL_ID`, `SAVE_DIR`,
`OFFLOAD_DIR`, `CALIBRATION_FILE`, `CALIBRATION_FORMAT`,
`NUM_CALIBRATION_SAMPLES`, `MAX_SEQ_LENGTH`, `STEP` and `DEVICE`.
The defaults use 256 image-message samples, sequence length 4096, 50 SSZ steps
and `npu:0`. `OFFLOAD_DIR=None` uses `SAVE_DIR + "-offload"`.

```bash
ASCEND_RT_VISIBLE_DEVICES=10 python \
  examples/quantization_w4a8_int8/glm53_flash_w4a8c8_quarot_flex_ssz_example.py
```

No command-line arguments are required. Running the file loads the model,
calibrates, quantizes and saves it. The calibration loader checks image tensors
and sequence lengths as it consumes each sample. All devices use native
`load_context` for model loading and MoE conversion.
Use distinct source/output/offload directories and a fresh output directory;
the example no longer validates these configuration values. Start from the
original unquantized, untransformed BF16 source. MTP is included when present.

Export writes the recipe's three known groups with HF and serving namespaces,
then checks saved tensor metadata and projection coverage. This entrypoint does
not repair arbitrary existing checkpoints or generate configuration backups.

The model uses MLP-only weight quantization. Attention, KDA, indexer, router,
vision, mHC and heads remain floating; required offline rotations and smoothing
compensations still update their floating weights. C8 is runtime-dynamic and is
selected independently in the inference backend. Calibration does not generate
offline KV-cache scales. Keep evaluation sampling settings explicit: the saved
GLM generation configuration enables sampling when inherited sampling fields
are present so that Transformers strict save validation succeeds.

The separate `qwen3_6_moe_ssz_example.py` entrypoint remains available for Qwen MoE quantization.
The GLM model-free, AWQ, GPTQ and SSZ-only experiment entrypoints have been
retired. The current implementation is organized as follows:

| Responsibility | Framework module under `src/llmcompressor/` |
| --- | --- |
| Model loading and single-step MTP | `modeling/glm5_next/model.py` |
| Temporary calibration forwards | `modeling/glm5_next/calibration.py` |
| GLM transform topology and parameter references | `modeling/glm5_next/transforms.py` |
| GLM QuaRot lifecycle | `modifiers/transform/quarot/glm5_next.py` |
| GLM FlexSmooth lifecycle | `modifiers/transform/flex_smooth/glm5_next.py` |
| Architecture-independent strict weight observers | `modifiers/quantization/ssz/observer.py` |
| HF text/image calibration inputs | `datasets/calibration.py` |
| CT metadata and export checks | `modeling/glm5_next/export.py` |

The three native `oneshot` calls stay visible: rotation, calibrated smoothing,
then one `QuantizationModifier` with dense/routed/shared config groups. The
groups are declared explicitly, without a conditional recipe generator or
per-family execution loop. Common call arguments are declared once. After
native compressed save, `finalize_export` retains all three groups and serving
target aliases.

A target regex selects a module; it cannot fold a norm, compensate every branch
of a rotation, construct MTP inputs or define a calibration forward. The GLM
model/transform modules implement those operations. The current generic QuaRot
and FlexSmooth implementations do not cover this full GLM53 topology and MTP
contract, so replacing the adapters with generic modifier names would change
the quantization workflow. The recipe itself contains configuration only.
