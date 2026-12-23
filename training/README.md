# Training a NammaRetina candidate

## Follow-up result: the 90% target was not reached

Two actual CPU experiments were run: APTOS-only convolutional fine-tuning
(eight completed epochs, no improvement over the baseline) and mixed APTOS /
EyePACS fine-tuning (12 epochs). The full 35,126-image resized EyePACS dataset
was downloaded and checksum-verified; the CPU training experiment used a
seeded, balanced 1,000-image subset, not the full dataset.

| Model | Validation accuracy | Test accuracy (354 images) |
|---|---:|---:|
| Preserved baseline | 77.56% | 82.77% (293/354) |
| Mixed-data single network | 78.39% | Not separately evaluated |
| Validation-selected 50/50 ensemble | 78.67% | 82.49% (292/354) |

The ensemble's image-level bootstrap 95% accuracy interval is 78.53–86.16%,
macro-F1 is 0.609, and QWK is 0.832. It did not improve held-out performance;
the baseline remains the retained model. Neither experiment established a
score above 90%, and no replacement was activated in production. Detailed
reports are in `results/followup_*.json`.

The larger GPU recipe below is an unexecuted follow-up, not an achieved score.
More data, GPU access, or longer training does not guarantee the target.

For the follow-up experiment targeting over 90% held-out accuracy, use
[MultiDataset_GPU.ipynb](MultiDataset_GPU.ipynb). It downloads a checksum-pinned
35,126-image resized EyePACS source and APTOS, then uses a seeded, capped
supplementary subset for convolutional fine-tuning. The CPU experiment uses
200 supplementary images per grade; the GPU recipe supports 1,000 per grade.
Exact raw/prepared duplicates are excluded against every APTOS split. This is
not verification of patient-level isolation across sources or all near-duplicates.
The 90% value is a target, not a measured result or a deployment guarantee.

```bash
python -m training.download_data --dataset eyepacs224
python -m training.finetune --baseline training/outputs/cpu_candidate \
  --run-dir training/outputs/eyepacs_finetuned \
  --extra-root training/data/eyepacs224 --extra-per-class 200 \
  --epochs 12 --batch-size 32 --learning-rate 1e-5 \
  --class-weight-power 0 --train-last-layers 30 --no-test
python -m training.select_ensemble --baseline training/outputs/cpu_candidate \
  --candidate training/outputs/eyepacs_finetuned \
  --run-dir training/outputs/selected_candidate
```

The last command compares single networks and a small set of convex prediction
averages on validation accuracy, preferring a single network on ties, and only
then evaluates the test set. It checks prediction parity after serialization.
An ensemble needs more memory and inference time; its Grad-CAM targets the
baseline branch, not both networks. See the exported `gradcam_scope` field.
The existing APTOS test benchmark has already been inspected for the baseline;
an independent external evaluation is required for an unbiased final claim.

The new trainer fixes EfficientNet's input normalization, audits exact duplicate
images before training, and selects checkpoints using validation accuracy. It
exports a model compatible with the current app and checks inference and real
Grad-CAM after serialization. A higher score is a measured outcome, not a promise.

## Completed CPU experiment

The frozen-backbone candidate trained on 2,789 images and was selected on 361
validation images. It was then evaluated on 354 held-out images:

| Metric | Measured result |
|---|---|
| Test accuracy | 82.77% (293/354) |
| Image-level bootstrap 95% accuracy interval | 78.81–86.44% |
| Macro-F1 | 0.618 |
| Quadratic-weighted kappa | 0.840 |
| Balanced accuracy | 60.58% |
| Severe / proliferative class recall | 30.77% / 36.67% |
| Save/reload maximum probability difference | 0.0 |

The low rare-class recalls matter: overall accuracy is dominated by easier and
more common classes. This is a research baseline for further fine-tuning and
external evaluation, not a clinically validated release. The matching legacy
normalization recipe obtained 47.65% validation accuracy; the corrected recipe
obtained 77.56% on the same validation partition. This comparison includes fixing
pretrained normalization-state finalization, and does not recreate the missing
historical trained artifact.

The historical experiment wrote its candidate to
`training/outputs/cpu_candidate/efficientnetb0_dr.keras` (about 18.08 MiB). Its SHA256 is
`839b2f9c88a60b2273d5043f9a5eb53634c03d86da464a7aa589e4d54097803b`.
Committed metrics and experiment metadata are in [results/](results/); image data
and weights are excluded from Git. The archive is absent from this checkout. Load, prediction, and genuine Grad-CAM
smoke checks passed with TensorFlow 2.16.2 / Keras 3.3.3.

## Dataset

Source: [APTOS 224px color derivative, version 4](https://www.kaggle.com/datasets/sovitrath/diabetic-retinopathy-224x224-2019-data),
originally from [APTOS 2019](https://www.kaggle.com/competitions/aptos2019-blindness-detection/data).
The download is approximately 250 MB and contains 3,662 labeled images. It is a
resized copy of APTOS, not additional independent training data. Follow the
provider's applicable dataset terms for your intended use.

```bash
python -m training.download_data
```

The downloader pins the version and verifies SHA256. Training starts from the
committed `APTOS-19` split IDs. Identical decoded images cannot cross splits:
test takes precedence over validation, and validation takes precedence over
training. Groups with conflicting labels are quarantined entirely. This changes
the old split membership and must be disclosed with results. The current audit
retains 2,789 training, 361 validation, and 354 test images. Perceptual hashes are
not used for automatic filtering because distinct retinas can look similar.
No patient IDs are available, so patient-level isolation and elimination of all
near-duplicates are not established.

## High-resolution EyePACS experiment

[MultiDataset_GPU.ipynb](MultiDataset_GPU.ipynb) now uses the full original EyePACS training release and the production seed weights. The 384 px candidate streams images with a patient-grouped validation fold. It trains the upper blocks with inverse-square-root frequency weighting and focal loss. Validation macro recall selects the checkpoint. Inspect all five recalls and the confusion matrix. The original baseline training membership is unknown, so these are development metrics only. The 224 px derivative is unsuitable. No full training result is claimed.

## Earlier 224 px APTOS experiment

Open [Train_NammaRetina_GPU.ipynb](Train_NammaRetina_GPU.ipynb) in Google Colab,
select a T4 GPU runtime, and run the cells in order. The notebook clones this
repository, installs the training requirements, downloads the dataset, trains,
evaluates, and copies the artifacts to your own Google Drive. Use a Python 3.11
or 3.12 runtime for the pinned TensorFlow release. If Colab defaults to a newer
Python, choose an available past runtime in **Runtime → Change runtime type**
([official instructions](https://research.google.com/colaboratory/runtime-version-faq.html)). If dependency installation
requires restarting the runtime, restart and run from the first cell again.

The same command works in a GPU environment without a notebook:

```bash
python -m training.train \
  --data-root training/data/aptos224 \
  --run-dir training/outputs/gpu_candidate \
  --mode finetune --require-gpu \
  --head-epochs 40 --fine-epochs 20 --batch-size 32
```

The trainer first learns a classification head from cached ImageNet features.
It then fine-tunes the final convolutional layers with batch normalization
frozen. Conservative augmentation is applied in pixel space, before the app's
`[-1,1]` input transform. Square-root class weights temper class imbalance.
The fine-tuning checkpoint cannot overwrite a better frozen-head checkpoint.
Use `--no-test` while developing recipes. Do not choose hyperparameters using
the held-out test results.

## CPU baseline and local Jupyter

On this Intel Mac, a separate Python 3.11 environment has been installed at
`.venv-training/`; the app environment is unchanged. TensorFlow 2.16.2 is used
because official newer wheels do not support macOS x86.

```bash
.venv-training/bin/python -m training.train \
  --data-root training/data/aptos224 \
  --run-dir training/outputs/cpu_candidate --mode frozen

.venv-training/bin/jupyter lab
```

On another machine, create a Python 3.11 environment and install
`training/requirements.txt` first. A CPU baseline trains the classifier but does
not fine-tune the ImageNet backbone. Actual training speed depends on hardware.

## Why normalization changed inside the model

[EfficientNet already includes input preprocessing](https://www.tensorflow.org/api_docs/python/tf/keras/applications/EfficientNetB0)
and expects `[0,255]` pixels. The old notebook fed `[-1,1]` directly into it. The
new exported model contains a built-in `Rescaling(127.5, offset=127.5)` adapter
before EfficientNet, restoring its expected input range. The current app still
supplies shared Ben Graham image preparation and `[-1,1]` inputs, so an old and
a new model do not require incompatible changes to production preprocessing.
No custom Python layer is required to load the exported artifact.

## Read the result before promotion

The output directory contains:

| File | Purpose |
|---|---|
| `efficientnetb0_dr.keras` | Selected, production-compatible model |
| `metrics.json` | Validation/test accuracy, balanced accuracy, macro-F1, QWK, all five recalls, confusion matrix, referable-DR sensitivity/specificity, severe undergrading, and image-level bootstrap accuracy interval |
| `model_metadata.json` | Input/class contract, framework versions, seed, dataset and manifest fingerprints |
| `model.sha256` | Integrity digest for Render |
| `manifest.csv`, `data_audit.json` | Exact image membership and exclusions |
| `test_predictions.csv` | Auditable per-image held-out scores |
| `validation_history.jsonl` | Selection history without test-set tuning |

The old notebook records approximately 75.41% accuracy, but its trained artifact
is absent. That score is not a controlled baseline against the new model: split
membership changes after duplicate quarantine. Do not advertise the numerical
difference as a validated improvement. An APTOS test score alone also does not
establish clinical accuracy or generalization to other cameras or populations.

## Render production steps

The deployed artifact uses SHA-256 `9e7afafdf822c4ced844a503c9ffe4dd6c1a5278064976b9c5a1808ef7296fb0`.
The CPU candidate and follow-up ensemble are historical experiments. Their validation and test scores
apply only to the artifacts recorded in the experiment metadata. A new model release requires a reviewed
change to PRODUCTION_MODEL_SHA256 in config.py alongside the model URL and checksum.


1. Keep the selected `.keras` file and its metrics together. Do not commit image
   data or trained weights to Git. Compare validation results and every class's
   recall; use an unchanged independent evaluation set for later comparisons.
2. Upload the selected artifact to a stable HTTPS file host, or to Google Drive
   with file-download access. A Google Drive file link is supported by the app.
   Preserve the previous model URL/checksum to permit rollback.
3. In the existing Render service's environment set `MODEL_URL` to that download
   URL and `MODEL_SHA256` to the 64 hexadecimal characters in `model.sha256`.
4. Deploy the code containing checksum support and restart/redeploy the service.
   Do not attempt to train inside the Render web process. Training is separate.
5. Open `https://nammaretina.onrender.com/health`. Check `model_available: true`
   and that `model_sha256` exactly matches the exported digest. The endpoint
   returns 503 if either the database or model is unavailable.
6. Check `database_available: true` as well. If it is false, restore the Supabase
   project and valid `SUPABASE_URL`, `SUPABASE_KEY`, and `SUPABASE_SERVICE_KEY` as
   needed. Database connectivity is independent of model loading.
7. Sign in with an approved account, analyze a known validation image, open the
   XAI page, and download its PDF. Confirm that the model runs and real Grad-CAM
   is available. This smoke test confirms integration, not clinical validation.

If a better GPU candidate is trained later, repeat promotion with its own URL
and checksum. Full GPU training, external validation, and release review are
separate from the CPU baseline.
