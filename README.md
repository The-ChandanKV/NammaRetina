<div align="center">
  <img src="assets/readme/hero.svg" alt="NammaRetina — See Beyond the Scan" width="100%">

  **Explainable diabetic retinopathy screening research**

  [Features](#features) · [Pipeline](#pipeline) · [Performance](#performance) · [Technology](#technology) · [Quick Start](#quick-start) · [Team](#team)
</div>

> **Research demonstration only.** A low predicted grade cannot exclude advanced disease. This project is not a validated clinical diagnostic tool.

## Features

![Project features](assets/readme/features.svg)

## Pipeline

![Screening pipeline](assets/readme/pipeline.svg)

![Five severity grades](assets/readme/severity.svg)

## Performance

![Pinned model IDRiD benchmark](assets/readme/performance.svg)

The pinned model achieved 48/103 exact classifications on IDRiD. Severe recall was 0/19 and proliferative recall was 4/13. See the [benchmark](evaluation_runs/idrid_litert_9e7afafd/metrics.json). Research candidate results must not be attributed to this deployed model.

## Technology

![Technology stack](assets/readme/stack.svg)

## Team

Chandan K V · Pranav R H · Jhenkar D · Jyothiradhitya P

---

# NammaRetina

**Modular pipeline for diabetic retinopathy screening research**

NammaRetina connects a five-grade classifier, Grad-CAM, optional LIME, descriptive visit history, an illustrative attention overlay and PDF reporting. The default explanation is rule-based. No autonomous agents or future damage predictions are involved.

**Research demo only.** On 103 IDRiD test images the pinned model assigned the correct grade to 48 (46.60%). Exact recall was 0/19 for severe and 4/13 for proliferative DR. A low grade cannot exclude advanced disease. See [the benchmark](evaluation_runs/idrid_litert_9e7afafd/metrics.json) and [project report](MAJORR_MAY.pdf).

---

## Quick Start

### 1. Clone and install dependencies

```bash
git clone https://github.com/The-ChandanKV/NammaRetina.git
cd NammaRetina
pip install -r requirements.txt
```

### 2. Set up required environment variables

Create a `.env` file in the project root using `.env.example`. Supabase credentials are required; LLM API keys are optional. External calls are disabled by default to avoid charges and data sharing. Only with explicit ALLOW_EXTERNAL_LLM=1 does the system try providers in this order and fall back to rule-based explanations if none are set:

```env
# Google Gemini (recommended — already referenced in config.py)
GEMINI_API_KEY=your-gemini-api-key

# OR OpenAI
OPENAI_API_KEY=your-openai-api-key

# OR HuggingFace
HUGGINGFACE_API_KEY=your-huggingface-api-key

# Required at startup, including development. Empty, default, change-me and short keys fail.
SECRET_KEY=<generate a private random value as described below>
```

### Private image handling and offline exchange

Uploads are decoded to an oriented RGB PNG without source metadata. Check for
identifiers in the actual pixels before upload. The application cannot remove them.
LIME overlays and their checksummed metadata use private reports storage.
The simulation preview fits within 1024 pixels per side. The stored scan retains
its original resolution.

Use Export FHIR on a patient for an R4 collection. Use Export DICOM on a report
for a single-frame RGB Secondary Capture with a local patient ID and new UIDs.
Verify the patient and study mapping before importing either file. Both files
are sensitive. No external EHR or PACS receives data automatically.

### 3. Provide the production model for screening

Use [the corrected GPU training notebook](training/Train_NammaRetina_GPU.ipynb) and
[the training/deployment guide](training/README.md). The trainer downloads a versioned
APTOS derivative, quarantines exact duplicates, selects on validation accuracy, and
exports a compatible `efficientnetb0_dr.keras` with metrics and a SHA256 digest.

Production and the local verified archive use the following SHA-256 digest (17,638,436 bytes).

`9e7afafdf822c4ced844a503c9ffe4dd6c1a5278064976b9c5a1808ef7296fb0`

This pin identifies the classifier evaluated on IDRiD. Its original training manifest is unavailable. The two research digests in
`training/results` identify separate artifacts. Never attribute their scores to the deployed model.

For Python 3.11 development, put the matching archive at `models/efficientnetb0_dr.keras`.
A fresh checkout needs this local file or an HTTPS MODEL_URL. Clinical Docker builds use
`docker build --build-arg MODEL_URL -t retina .` with the URL exported in the shell, or
`docker build --build-context weights=./models -t retina .` for a local archive.
Run `docker run --rm --network none --memory 512m retina python -m tests.inference_smoke`.
Missing weights produce an explicit redirect-only warning and block clinical WSGI startup.
A digest mismatch aborts conversion. Both training and conversion use TensorFlow 2.16.2,
Keras 3.3.3, NumPy 1.26.4 and OpenCV 4.10.0.84. The Linux image tests conversion against
Keras and exercises LiteRT inference and Grad-CAM with a generated input.

### 4. Build the public landing page (required once / after UI changes)

The public landing page lives in `landing-source/` and compiles to `static/landing/`:

```bash
cd landing-source
npm install
npm run build
cd ..
```

Docker builds this automatically during image creation. Locally, rebuild whenever you change landing components.

### 5. Run the application

```bash
python app.py
```

Then open **http://localhost:5001** — the public landing page loads at `/`. Use **Sign In** for the clinical app.

### 6. Configure clinical access

Apply migrations in order to the existing Supabase schema. The patient_workflows migration
requires clinical_access. Legacy SQLite and demonstration media are excluded from Git and Docker.
Use the organization-scoped **Edit patient** page to update demographics, check potential duplicates
and record an MRN. Administrators can archive, restore and merge records. Archiving is reversible.
A confirmed merge permanently transfers history and retains an archived source. Restore clears assignment.
Longitudinal comparisons use the same recorded eye. Legacy unspecified eyes form their own group.

**Review and versions** records an authenticated attestation with timestamp, note and an immutable
database snapshot. The signed PDF has a unique private storage key and its checksum is checked on download.
Ordinary exports remain unsigned. **Export FHIR** downloads an R4 collection with Patient and preliminary
DiagnosticReport resources. Receiving-system validation, hospital integration, legal signature qualification,
regulatory compliance and prospective clinical evaluation require separate work.

GitHub Actions runs the Python suite, PostgreSQL migration tests, frontend checks and Linux build.
Set the repository variable MODEL_URL to a public download to enable real-weight CI checks.
Render performs the same inference smoke test during clinical builds. The CI jobs require no patient data.


Use a private random SECRET_KEY generated once with `python -c "import secrets; print(secrets.token_urlsafe(48))"`.
Set APP_ENV=production for HTTPS deployments and TRUST_PROXY=1 only behind a single trusted reverse proxy. Render enables both automatically.

Apply the clinical access migration under `supabase/migrations` to a copy of the existing schema first.
It groups legacy data in organization 1, keeps admins active, disables previously auto-provisioned doctors and leaves legacy patients unassigned.
The old application is incompatible with these changes. Coordinate the schema and app cutover with sign-ins and writes paused.
For a new installation, provision the first verified Supabase Auth account and its administrator row in user_roles (user_id, username, role, org_id) through a trusted database administrator.
Set NAMMA_ORG_ID for offline administrative imports.

Apply the Google access approval migration before deploying the updated sign-in and Team access pages.
New verified Google sign-ins create an inactive pending doctor membership in the intake organization
(`NAMMA_SIGNUP_ORG_ID`, default 1). They cannot access clinical records until approved.
Administrators land on **Team access** after ordinary sign-in and can approve or reject each email request.
Approval is stored in Supabase and applies to the same Auth UUID on subsequent sign-ins; rejected or inactive
accounts stay blocked until an administrator explicitly restores access. Doctors land on the clinical dashboard.
Use **Add account** to create an already-approved password account. Assign a patient by ID.
Doctors see their own new patients and current assignments. Administrators see all patients in their organization.
Logout revokes all sessions for the user. Role changes and deactivation invalidate existing sessions on the next request.
Directory counts and filters apply to the displayed page. Production rate limits share PostgreSQL counters across workers. Development uses local windows.
The private audit_events table records access attempts and administrative actions, including request IP and user agent.

> To run with the auto-reloader/debugger for local development, set `FLASK_DEBUG=1`. Debug mode is
> **off** by default so it is never accidentally enabled in production.

---

## Full Pipeline

When you upload a retinal image through the web interface, the following pipeline runs automatically:

1. **Image Upload** — Retinal fundus photograph is saved to `static/uploads/`
2. **Patient Registration** — Patient details are stored in Supabase
3. **Model Prediction** — EfficientNetB0 classifies DR severity (0–4)
4. **Grad-CAM Heatmap** — Highlights the retinal regions influencing the prediction
5. **Progression Tracking** — Compares current severity against prior scans
6. **Longitudinal Progression Analysis** — Descriptive severity timeline from recorded visits (not a clinical forecast); optional illustrative spatial attention overlay
7. **Treatment Recommendation** — Rule-based clinical follow-up guidance
8. **LLM Explanation** — Plain-language summary for doctors and patients
9. **Database Record** — Full report saved to Supabase
10. **PDF Report** — Downloadable medical report generated via ReportLab

---

## Web Routes

| Route | Method | Auth | Description |
|---|---|---|---|
| `/` | GET | Public | Premium landing page (Vite build in `static/landing/`) |
| `/landing/<path>` | GET | Public | Landing JS/CSS/images only (no patient files) |
| `/login` | GET/POST | Public | Sign-in (existing Flask auth) |
| `/register` | GET/POST | Admin | Create approved doctor accounts |
| `/logout` | POST | — | Sign out → returns to landing |
| `/scan` | GET | Required | Retinal upload form (endpoint name: `index`) |
| `/upload` | POST | Required | Runs the full diagnostic pipeline |
| `/result/<report_id>` | GET | Required | Displays the diagnostic result |
| `/dashboard` | GET | Required | Doctor dashboard — all patients and reports |
| `/download/<report_id>` | GET | Required | Downloads the PDF report |
| `/xai/<report_id>` | GET | Required | Grad-CAM + on-demand LIME explainability |
| `/xai/<report_id>/lime` | POST | Required | Generate genuine LIME for the predicted class |
| `/evaluation` | GET | Admin | Research model-evaluation dashboard |
| `/files/<subdir>/<filename>` | GET | Required | Serves uploaded images, heatmaps, and simulations |

Only administrators can create clinical accounts.

### Landing ↔ Flask integration

- Source: `landing-source/` (React + Vite + Tailwind)
- Build output: `static/landing/` (committed or produced in Docker)
- Sign In uses a real `<a href="/signin">` so Flask handles authentication
- `/static/uploads|heatmaps|reports|simulations` remain blocked; only `/static/css/*` and `/landing/*` are public

---

## Project Structure

```
NammaRetina/
├── app.py                     # Flask web application (Phase 10)
├── config.py                  # Central configuration
├── database.py                # Supabase database layer
├── model_loader.py            # Model loading and prediction
├── gradcam.py                 # Grad-CAM heatmap generation (Phase 5)
├── preprocess_local.py        # Image preprocessing pipeline (Phase 2)
├── progression.py             # Progression tracking (Phase 6)
├── progression_analysis.py    # Longitudinal severity analysis
├── simulation.py              # Illustrative spatial attention overlay
├── lime_explainer.py          # Genuine LIME (perturbation + Ridge surrogate)
├── model_evaluation.py        # Clinical research evaluation metrics
├── explainability_evaluation.py
├── evaluation_reports.py      # Load evaluation runs for admin UI
├── treatment.py               # Treatment recommendations (Phase 8)
├── llm_agent.py               # LLM integration (Phase 9)
├── reporting.py               # Shared examination snapshot and report format
├── report_generator.py        # Standardized PDF report generation
├── requirements.txt           # Python dependencies
├── APTOS-19/                  # Dataset metadata (CSVs)
├── Colab Notebooks/           # Training and augmentation notebooks
├── models/                    # Trained model files (.keras)
├── static/
│   ├── uploads/               # Uploaded retinal images
│   ├── heatmaps/              # Grad-CAM heatmap outputs
│   ├── reports/               # Generated PDF reports
│   └── simulations/           # Simulation outputs
├── reports/                   # Progression graphs
└── templates/
    ├── index.html             # Upload page
    ├── result.html            # Result display page
    ├── dashboard.html         # Doctor dashboard
    ├── login.html             # Sign-in page
    └── register.html          # Account creation page
```

---

## Implementation Phases

| Phase | Component | Module |
|---|---|---|
| 1 | Dataset Preparation | `APTOS-19/` |
| 2 | Preprocessing Pipeline | `preprocess_local.py` |
| 3 | CNN Model (EfficientNetB0) | `Colab Notebooks/` |
| 4 | Model Training | `Colab Notebooks/` |
| 5 | Grad-CAM Integration | `gradcam.py` |
| 6 | Progression Tracking | `progression.py` |
| 7 | Illustrative attention simulation | `simulation.py` |
| 8 | Treatment Recommendation | `treatment.py` |
| 9 | LLM Integration | `llm_agent.py` |
| 10 | Flask Web Application | `app.py` |
| 11 | Doctor Dashboard | `templates/dashboard.html` |
| 12 | Report Generation | `report_generator.py` |

---

## DR Severity Levels

| Stage | Label | Recommendation |
|---|---|---|
| 0 | No DR | Routine yearly screening |
| 1 | Mild | Monitor blood sugar and follow-up |
| 2 | Moderate | Ophthalmologist consultation advised |
| 3 | Severe | Immediate specialist consultation |
| 4 | Proliferative DR | Urgent retinal treatment required |

---

## Technology Stack

- **Python**, **TensorFlow / Keras**, **EfficientNetB0**
- **OpenCV**, **Pillow**, **Matplotlib**
- **Flask**, **Supabase Auth / Postgres / Storage**
- **ReportLab** (PDF generation)
- **Google Gemini / OpenAI / HuggingFace** (LLM integration)

---

## Team

g7 — Pranav, Chandan, Jyotir, Jhenka


## Regression checks and deployment

Run `.venv/bin/python -m unittest discover -s tests -v` (or `python` in your activated environment).

### Standardized patient reports

Every examination uses the same eight sections in the browser and PDF: patient information,
screening result, standardized interpretation, recommendation, history through that examination,
scan and Grad-CAM, illustrative spatial simulation, and supplementary AI explanation.
Missing images or supplementary text leave an explicit unavailable notice; they do not remove
sections. A valid recorded result can still be exported when its images are unavailable.

`reporting.py` builds the shared snapshot. Comparisons exclude later examinations, including
later reports on the same day, and ignore records without a valid prediction. Patient overview
and directory status use the same report-derived history instead of a potentially stale
Progression row. Stored AI prose is supplementary; the main interpretation uses recorded fields.

PDF format v7 stores `report_<id>_v7.pdf` locally and under `reports/pdfs/` in Storage.
The filename includes the patient revision when available and the digest of any saved LIME
overlay. Generating LIME therefore refreshes the next unsigned download. PDF export never
runs LIME. Existing signed versions retain their original bytes.
Opening Export PDF automatically builds this format if it is missing; old PDFs do not need a
database migration. Regenerate PDF explicitly rebuilds it. Text is escaped and wrapped, images
preserve their aspect ratio, and complete files replace the cache atomically. Optional AI-text,
PDF, or PDF-storage failures retain the saved examination and allow later export retries.
The suite mocks external services and must not write to production Supabase. Legacy SQLite `db_path`
arguments now fail explicitly rather than silently writing to the configured Supabase project.

Follow-up scans must be started from the patient record to preserve its ID. Entering patient details
on the new-scan form creates a new patient, even if another record has the same demographics.
Training data preparation and online inference share `retinal_preprocessing.py`.

All POST forms require a session CSRF token. Generated files under `/static/` are blocked; private
artifacts are accessed through report-scoped authenticated routes. PDFs and
source images can be restored from storage after a deployment. Failed storage writes are surfaced.

XAI displays only recorded classifier scores. Older reports without probability metadata show it as
unavailable. Image-processing lesion indicators are heuristic measurements, not model attributions.
Grad-CAM failure is shown as unavailable and does not generate a synthetic attention map.

Render deploys the GitHub `main` branch. `/health` exposes the running Render commit and whether the
model is available; responses include `X-App-Revision`. The endpoint returns HTTP 503 when the database or model is unavailable, and HTTP 200 only when
both are available. It does not validate model quality. Set `MODEL_URL` or provide model weights to enable analysis.

The free Render Docker deployment converts the checksum-verified Keras model to a
float32 LiteRT artifact during the build. The conversion checks classifier scores and
Grad-CAM for all five target classes against the original model. `MODEL_URL` must
be publicly downloadable and `MODEL_SHA256` must identify the source weights.
The deployed web process uses the lightweight interpreter and verifies the converted
artifacts against the source digest. Local Python execution can still use the original
Keras model. The extracted Grad-CAM head supports the current EfficientNetB0 model;
incompatible head architectures fail the build until their explanation path is validated.


## Reproducing the deployed model benchmark

Use the Linux model-export environment with Python 3.11, requirements-model.txt, ai-edge-litert==2.1.0, Pillow==11.3.0 and scikit-learn==1.7.2. Place the verified archive in models/. Download B. Disease Grading.zip from [Porwal et al., IDRiD (2018), CC BY 4.0](https://doi.org/10.5281/zenodo.17219542).

```sh
python export_lite.py /tmp/dr.tflite
MODEL_LITE_PATH=/tmp/dr.tflite python -m training.evaluate_idrid "/path/B. Disease Grading.zip" evaluation_runs/reproduction
```

The [per-image scores](evaluation_runs/idrid_litert_9e7afafd/predictions.csv) cover all 103 public testing images, including the two intake flags. Five images previously appeared in website checks. The split is external to the documented APTOS experiments. Training overlap for this deployed file cannot be ruled out. Only matching source digests appear on the admin dashboard. Per-image bootstrap intervals do not account for paired eyes.

The upload heuristic checks size, field border and shape, colour, exposure, contrast, focus and dark line structure before inference. It can accept non-retinal photos or reject usable fundus images. It cannot certify identity or clinical gradability. See [384 px EyePACS experiment](training/MultiDataset_GPU.ipynb) for the separate training plan.

## Progression analysis, LIME, and evaluation

### Longitudinal analysis vs forecasting

`progression_analysis.py` compares recorded ordinal DR grades (0–4) across dated examinations, including intervals and direction of change. Apparent improvement does **not** prove clinical recovery. No supervised progression-risk model is trained because the repository lacks patient-linked longitudinal outcomes with defined horizons.

The spatial overlay in `simulation.py` is labeled **Illustrative Spatial Simulation — Not a Clinical Forecast**. It remaps Grad-CAM attention with FOV masking; it does not invent lesions or claim future spread.

### Grad-CAM vs genuine LIME

- **Grad-CAM** (`gradcam.py`): class-specific CNN activation maps.
- **LIME** (`lime_explainer.py`): SLIC (or grid) superpixels → batched perturbations → Ridge surrogate on the black-box class score. Generated on demand via `/xai/<id>/lime` and cached under `static/reports/lime_<id>.*`.
- The older heatmap-ranked region panel is **not** LIME.

Highlighted regions are not confirmed pathological lesions. Agreement between Grad-CAM and LIME does not establish diagnostic correctness.

### Running independent evaluation

```bash
# From saved predictions (y_true + probabilities):
python model_evaluation.py --predictions path/to/preds.npz --dataset aptos --split test

# Import a prior training/results metrics JSON (partial fields only):
python model_evaluation.py --import-legacy training/results/cpu_metrics.json --dataset aptos_internal_validation
```

Runs are written to timestamped folders under `evaluation_runs/` (JSON, CSV, markdown). The admin page `/evaluation` displays completed runs only — never fabricated metrics. External validation remains pending until a non-overlapping scored dataset run is produced.

Bootstrap 95% CIs are image-level by default, or patient-level when `patient_ids` are supplied.

### Computational notes

LIME runs on demand. Local execution defaults to 160 perturbations with batched inference. On Render, the UI uses 64 perturbations of 25 regular-grid regions, scored one image at a time to limit memory use. Both modes fit a weighted Ridge surrogate and report its local fidelity.

---

## Clinical Limitations and Research Status

Technical implementation, Grad-CAM/LIME visualizations, illustrative spatial overlays, and internal evaluation metrics do **not** establish clinical effectiveness, diagnostic reliability, or regulatory approval. NammaRetina is a screening-assistance research system; clinician review remains required. Do not treat highlighted regions as confirmed lesions or treat illustrative simulations as prognoses.

---

## Latest training experiment

A separate, undeployed CPU candidate (839b2f9c...) achieved **82.77% accuracy on 354 held-out images**,
macro-F1 **0.618**, and quadratic-weighted kappa **0.840**. Predictions are unchanged
by serialization, and prediction/Grad-CAM checks passed. Severe and proliferative
class recalls remain low; this is a research baseline for GPU fine-tuning and external
validation. The old notebook score is not directly comparable because duplicate
quarantine changes evaluation membership.

See [measured results](training/results/cpu_metrics.json),
[the GPU notebook](training/Train_NammaRetina_GPU.ipynb), and
[the model promotion steps](training/README.md#render-production-steps).


## Project audit fixes (5 November 2026)

- Database list/history queries page through results instead of silently accepting Supabase's row limit. Storage existence checks search and page for the requested filename.
- Restored images remain usable when Storage URL signing is unavailable. Local file serving stays within the requested artifact category.
- Sign-in destinations survive password errors and Google sign-in. OAuth callbacks require a browser-bound PKCE verifier; obsolete bearer tokens in URLs are rejected. Google sign-in requires an approved Supabase identity.
- Grad-CAM scalar maps are projected back through the exact inference crop into original-image coordinates. The RGB overlay and a separate grayscale `*_gradcam_attention.png` are persisted. Shared preprocessing produces the same classifier pixels as before.
- Illustrative simulations use genuine scalar attention, reject RGB overlays and empty maps, and use versioned `*_simulation_v2.png` caches. Viewing or exporting an older report reuses stored attention or a cached simulation. If neither is available, the report shows the simulation as unavailable without running the classifier again. Grad-CAM computes gradients only through layers after the target feature map to reduce memory usage during new screening.
- Model initialization is serialized across worker threads. Temporary load/download failures can recover after a 30-second backoff. Images exceeding 20 megapixels are rejected before inference to bound decoding memory.
- Supplementary fallback text describes predicted grades rather than claiming detected lesions or biological recovery. Remote text providers have explicit timeouts.
- Patient-cluster bootstrap repeats all observations for each sampled patient, including repeated draws. Undefined statistics remain null. Evaluation input validation rejects empty/noninteger labels and invalid prediction archives; NPZ files cannot unpickle Python objects.
- Evaluation run paths are sanitized and unique. Metrics publish atomically after the other artifacts, and the dashboard skips corrupt newer runs. Legacy imports retain their actual split and leave missing metrics unavailable.
- Constant-map diagnostics handle undefined correlation, deletion AUC works across supported NumPy versions, and invalid LIME parameters/cache metadata are rejected.
- The patient-entry CLI uses the current Supabase helpers. Legacy SQLite/simulation test entry points now run the current isolated tests rather than writing demo data or asserting obsolete simulation behavior.
- Frontend tests exercise the actual Flask SPA, with working lint and type checks. Patched development dependencies are locked, including a minimatch override for the known glob-expansion advisory. The build includes type checking.

Audit checks use synthetic records and mocked services; the saved classifier is also smoke-tested with a synthetic image. They do not constitute a manual review of every live patient record or a new clinical accuracy evaluation. Existing experiment result files and model weights are preserved.


![NammaRetina research disclaimer](assets/readme/footer.svg)
