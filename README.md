# PneumoScan

**An educational deep-learning system for classifying chest X-ray images as *Normal* or *Pneumonia*, with Grad-CAM explanations, image-quality checks and PDF research reports.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.20-FF6F00?logo=tensorflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.50+-FF4B4B?logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/code-MIT-green)
![Status](https://img.shields.io/badge/status-educational%20prototype-orange)

> [!WARNING]
> **Medical disclaimer.** PneumoScan is an **educational and research project**. It is **not a medical device**, has **not been clinically validated**, and is not approved by any regulatory authority. Its output is **not a diagnosis** and must never be used to make decisions about a patient's care. Always consult a qualified healthcare professional.

[Русская версия / Russian version](docs/README.ru.md)

---

## Table of contents

1. [Overview](#overview)
2. [Objectives](#objectives)
3. [Features](#features)
4. [Screenshots](#screenshots)
5. [Technologies](#technologies)
6. [Architecture](#architecture)
7. [Repository structure](#repository-structure)
8. [Installation](#installation)
9. [Usage](#usage)
10. [Datasets](#datasets)
11. [Model](#model)
12. [Limitations](#limitations)
13. [Privacy and security](#privacy-and-security)
14. [Testing](#testing)
15. [Deployment](#deployment)
16. [License and attribution](#license-and-attribution)
17. [Authors](#authors)

---

## Overview

PneumoScan is a university-level student project that demonstrates how a convolutional neural network (CNN) can be applied to chest radiographs. A user uploads a chest X-ray (or picks one from a bundled, openly licensed demonstration set); the application checks image quality, runs the trained model, visualises which regions influenced the prediction with Grad-CAM, and produces a downloadable PDF report. Every examination can be saved to a local history.

The trained model (`models/pneumonia_cnn_model.keras`) and its training notebook (`notebooks/x_ray.ipynb`) are kept exactly as produced by the team: **the model was not retrained** for this application. The user interface is in **Russian**.

## Objectives

- Build an end-to-end, reproducible pipeline from a public dataset to a working web application.
- Reproduce the training-time preprocessing exactly at inference time.
- Make model behaviour inspectable through explainability (Grad-CAM) and transparent reporting of metrics and limitations.
- Practise responsible handling of medical imaging data: open licences, de-identification, no personal data, no exaggerated claims.

## Features

| Feature | Description |
|---|---|
| **Image upload** | Drag-and-drop JPG/JPEG/PNG up to 15 MB; preview, dimensions, file size; replace/remove; signature and integrity checks; protection against decompression bombs; clear error messages. |
| **Image-quality check** | Resolution, aspect ratio, brightness, contrast, over/under-exposure, sharpness (variance of Laplacian), colourfulness, empty images. Verdict *Good / Acceptable / Low* with an explanation. Heuristic only — it does not affect the model. |
| **Neural-network analysis** | Preprocessing identical to training (bilinear resize to 150 × 150); class *Normal / Pneumonia*, model score (sigmoid output), threshold 0.5. |
| **Grad-CAM explanations** | Heat map from the last convolutional layer (`conv2d_2`); *Overlay*, *Original*, *Heat map* and *Side-by-side* modes; adjustable opacity; colour scale. |
| **PDF report** | Examination ID, date and time, image details, quality assessment, model result, Grad-CAM, limitations and disclaimer. Cyrillic font embedded. |
| **Examination history** | SQLite storage; search by ID, file name or internal code; filters by period, result and quality; reopen results, download reports, delete with confirmation. |
| **Demonstration set** | 1,000 openly licensed images (500 Normal + 500 Pneumonia; children, adolescents and adults) with a filterable, paginated gallery. |
| **Dataset tooling** | Scripts to build and validate the demonstration set and to audit train/val/test leakage. |
| **Public mode** | For public deployments nothing a visitor uploads is written to disk; history lives only in the visitor's browser session. |

## Screenshots

| Home | Upload & quality check |
|---|---|
| ![Home](docs/screenshots/home.png) | ![Upload](docs/screenshots/analysis_uploaded.png) |

| Result & Grad-CAM | Demonstration gallery |
|---|---|
| ![Result](docs/screenshots/analysis_result.png) | ![Gallery](docs/screenshots/samples.png) |

| Examination history | Model information |
|---|---|
| ![History](docs/screenshots/history.png) | ![Model](docs/screenshots/model.png) |

All images shown are from the public datasets described in [Datasets](#datasets).

## Technologies

| Area | Tools |
|---|---|
| Language | Python 3.11 (also tested on 3.13) |
| Deep learning | TensorFlow 2.20, Keras 3 |
| Web interface | Streamlit |
| Image processing | Pillow, NumPy |
| Data & charts | pandas, Altair |
| Reports | ReportLab |
| Storage | SQLite |
| Testing | pytest, pypdf |
| Deployment | Docker, Hugging Face Spaces, Streamlit Community Cloud |

## Architecture

```text
            ┌──────────────────────────── Streamlit UI (components/) ───────────────────────────┐
            │  Home · Analyse · Demonstration gallery · History · Model info · About            │
            └──────────────┬───────────────────────────────────────────────────────┬────────────┘
                           │ uploaded / sample image                               │
                           ▼                                                       │
 utils/validation.py ── signature, size, integrity, decompression-bomb checks      │
                           │                                                       │
                           ▼                         core/pipeline.py              │
 core/image_quality.py ── heuristic quality report ─┐                              │
 core/preprocessing.py ── EXIF fix → RGB → 150×150   │                              │
 core/predictor.py ────── Keras CNN → sigmoid score ├─► result ─► reports/pdf_generator.py (PDF)
 core/explainability.py ─ Grad-CAM on conv2d_2 ─────┘        └─► database/history.py (SQLite, data/)
```

- **`core/`** — machine-learning logic, independent of the UI and testable on its own.
- **`database/`** — SQLite schema and repository; parameterised queries; paths confined to `data/`.
- **`reports/`** — PDF generation with ReportLab.
- **`components/`** — one module per page plus the application shell.
- **`config.py`** — all paths and settings, overridable with environment variables.

## Repository structure

```text
PneumoScan/
├── app.py                      # entry point: streamlit run app.py
├── config.py                   # paths and settings (env-overridable)
├── models/
│   └── pneumonia_cnn_model.keras   # trained CNN (unchanged)
├── notebooks/
│   └── x_ray.ipynb             # original training notebook (unchanged)
├── core/                       # preprocessing, predictor, quality, Grad-CAM, pipeline, model card
├── database/                   # SQLite connection, schema and history repository
├── reports/                    # PDF report generator
├── components/                 # Streamlit pages and UI helpers
├── utils/                      # validation, helpers, sample-set access
├── scripts/                    # dataset build/validation, leakage audit, HF Spaces deploy
├── samples/                    # NORMAL/ (500), PNEUMONIA/ (500), dataset_metadata.csv
├── assets/                     # logo and DejaVu fonts
├── docs/                       # screenshots, leakage audit, Russian README
├── tests/                      # pytest suite
├── .streamlit/config.toml      # theme and hardened server settings
├── Dockerfile                  # container image (public mode)
├── requirements.txt            # runtime dependencies
├── requirements-dev.txt        # + testing dependencies
├── runtime.txt                 # Python version for cloud hosts
├── .env.example                # optional environment variables (no secrets)
└── LICENSE
```

`data/` (database, reports, previews) is created at runtime and is **never** committed.

## Installation

**Requirements:** Python 3.11, ~1.5 GB of disk space for dependencies. Git LFS is not required.

```bash
git clone https://github.com/YzaatKadyrkulov/PneumoScan.git
cd PneumoScan
python -m venv .venv
```

Activate the virtual environment:

```bash
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
# for development and tests
pip install -r requirements-dev.txt
```

## Usage

```bash
streamlit run app.py
```

Open <http://localhost:8501>.

1. Go to **«Проверить модель»** (*Analyse*) and upload a chest X-ray (JPG/PNG), or open **«Примеры рентгеновских снимков»** (*Samples*) and choose a demonstration image.
2. Review the image-quality report and press **«Начать анализ»** (*Start analysis*).
3. Inspect the predicted class, the model score and the Grad-CAM map.
4. Download the PDF report; the examination appears under **«История исследований»** (*History*).

**Environment variables** (all optional, see [`.env.example`](.env.example)):

| Variable | Default | Purpose |
|---|---|---|
| `PNEUMO_DATA_DIR` | `./data` | Directory for the database, reports and previews |
| `PNEUMO_DB_PATH` | `<data>/pneumoscan.db` | SQLite file |
| `PNEUMO_MODEL_PATH` | `models/pneumonia_cnn_model.keras` | Alternative model file |
| `PNEUMO_STORE_PREVIEWS` | `true` | Store downscaled previews for the history view |
| `PNEUMO_MAX_UPLOAD_MB` | `15` | Upload size limit |
| `PNEUMO_PUBLIC_MODE` | `false` | Keep everything in the visitor's session only |
| `TF_ENABLE_ONEDNN_OPTS` | `0` | oneDNN kernels were ~150× slower on the test CPU with identical results |

A full analysis takes about 0.5 s on a laptop CPU.

## Datasets

### Training data

**Chest X-Ray Images (Pneumonia)** — Kermany D., Zhang K., Goldbaum M. (2018), Mendeley Data, [doi:10.17632/rscbjbr9sj.2](https://doi.org/10.17632/rscbjbr9sj.2), licence **CC BY 4.0**. Paediatric anterior-posterior radiographs (age 1–5) from Guangzhou Women and Children's Medical Center, China. The model was trained on the [Kaggle copy](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia):

| Split | Normal | Pneumonia | Total |
|---|---:|---:|---:|
| train | 1,341 | 3,875 | 5,216 |
| val (unused in training) | 8 | 8 | 16 |
| test | 234 | 390 | 624 |

The dataset itself is **not** included in this repository; download it from the links above.

### Demonstration set (`samples/`)

1,000 de-identified images from two openly licensed sources, balanced by class and age group:

| Source | Licence | Images | Age information |
|---|---|---:|---|
| [NIH ChestX-ray14](https://www.kaggle.com/datasets/nih-chest-xrays/data) (Wang et al., CVPR 2017; NIH Clinical Center, USA) | Public domain / CC0 | 670 | Per image, 2–87 years |
| Kermany et al. (2018) — **test and val splits only** | CC BY 4.0 | 330 | Cohort only, 1–5 years |

- **No image was used to train the model**, so the set can be used for honest demonstrations.
- At most one image per patient; exact and pixel-level duplicates removed.
- NIH labels were mined automatically from radiology reports (reported accuracy > 90 %) and are not confirmed diagnoses.
- Ages above 89 were excluded to reduce re-identification risk; ages are stored only in the metadata and are not shown in the UI.
- Per-file source, licence, attribution and SHA-256 are listed in [`samples/dataset_metadata.csv`](samples/dataset_metadata.csv).

Rebuild and validate the set:

```bash
python scripts/build_sample_dataset.py --kermany <path>/chest_xray \
    --nih-csv <path>/Data_Entry_2017.csv --nih-images <png-folder> --download
python scripts/validate_dataset.py
```

### Data-leakage audit

[`scripts/audit_split_leakage.py`](scripts/audit_split_leakage.py) → [`docs/split_leakage_audit.md`](docs/split_leakage_audit.md). No exact or near duplicates were found **between** train/val/test; 30 duplicate groups exist **within** splits. 170 patient IDs appear in both the train and test Pneumonia folders, but with a different pneumonia subtype in every case, which suggests independent numbering. Patient-level leakage is therefore **neither proven nor ruled out**.

## Model

Sequential CNN trained from scratch in TensorFlow/Keras. Input 150 × 150 × 3, output one sigmoid neuron (score for *Pneumonia*). 4,828,481 parameters.

| Layer | Output | Parameters |
|---|---|---:|
| Augmentation: RandomRotation 0.1, RandomZoom 0.1, RandomContrast 0.1 (training only) | 150×150×3 | 0 |
| Rescaling 1/255 | 150×150×3 | 0 |
| Conv2D 32, 3×3, ReLU → MaxPooling 2×2 | 74×74×32 | 896 |
| Conv2D 64, 3×3, ReLU → MaxPooling 2×2 | 36×36×64 | 18,496 |
| Conv2D 128, 3×3, ReLU (Grad-CAM layer) → MaxPooling 2×2 | 17×17×128 | 73,856 |
| Flatten → Dense 128, ReLU → Dropout 0.5 | 128 | 4,735,104 |
| Dense 1, sigmoid | 1 | 129 |

**Training** (from `notebooks/x_ray.ipynb`): Adam, binary cross-entropy, batch size 32, up to 20 epochs, `EarlyStopping(monitor="val_loss", patience=7, restore_best_weights=True)`. Training stopped after 9 epochs and restored the epoch-2 weights. **The test split was used as `validation_data`.**

**Reported metrics** — `classification_report` from the training notebook on the 624-image test split:

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Normal | 0.89 | 0.76 | 0.82 | 234 |
| Pneumonia | 0.87 | 0.94 | 0.90 | 390 |
| Macro average | 0.88 | 0.85 | 0.86 | 624 |

Accuracy: **0.88**.

> [!IMPORTANT]
> Because the same test split was used for early stopping and epoch selection, these numbers are **not an independent estimate** and are likely optimistic. No ROC-AUC, calibration study, external validation or clinical evaluation has been performed. These figures say nothing about performance in clinical practice.

**Inference preprocessing:** EXIF orientation → RGB (greyscale replicated, alpha dropped, 16-bit PNG scaled to 8-bit) → bilinear resize to 150 × 150 without anti-aliasing or aspect preservation (identical to `image_dataset_from_directory`) → float32 in 0–255; normalisation happens inside the model. Score > 0.5 → *Pneumonia*, otherwise *Normal*.

**Grad-CAM:** layer `conv2d_2` (34 × 34), target is the final logit (negated for *Normal*). Tests verify that the auxiliary graph reproduces the model output and that the model output matches an independent NumPy implementation of the network.

## Limitations

- Single training source: paediatric images (age 1–5) from one hospital in China. Performance on adults, other devices or other institutions is unknown and may be substantially worse.
- Binary task only (*Normal / Pneumonia*); other diseases are not recognised and may be assigned to either class.
- The model does not verify that an image is a chest X-ray.
- The score is an uncalibrated sigmoid output, **not a probability of disease**.
- Metrics are likely inflated (see above); the training set is imbalanced (~2.9× more pneumonia).
- Images are squeezed to 150 × 150 without preserving aspect ratio; fine details are lost.
- Grad-CAM is low-resolution and shows influential regions, not confirmed pathology. On 100 held-out images, a median of 53 % of the map's weight fell in the central third of the image (mediastinum/neck) versus 35 % expected under uniformity, which may indicate reliance on non-lung features.
- Image-quality checks are heuristics, not clinical acceptance criteria.

## Privacy and security

- No patient data is requested. The optional internal code accepts only Latin letters, digits, `-` and `_`.
- Uploads, reports and the database are stored only in `data/`, which is excluded from Git and not served over HTTP (`enableStaticServing = false`).
- Logs contain only examination IDs and technical events — no file names or images.
- File paths read from the database are confined to `data/`; SQL queries are parameterised.
- **Public mode** keeps everything in memory for the visitor's own session; it is enabled automatically on Streamlit Community Cloud.
- No API keys, tokens or credentials are needed or stored. Deployment tokens are read from the local CLI login or environment variables only.
- **Do not upload images containing personal data** to any public deployment.

## Testing

```bash
pip install -r requirements-dev.txt
python -m pytest tests
```

The suite covers upload validation, preprocessing parity with training, predictor correctness, Grad-CAM consistency, quality checks, the database, PDF generation, the demonstration dataset and every application page.

## Deployment

**Docker / Hugging Face Spaces** (runs in public mode):

```bash
docker build -t pneumoscan .
docker run -p 7860:7860 pneumoscan
# or publish to a Hugging Face Space:
pip install huggingface_hub
hf auth login                      # a token with Write access; never commit it
python scripts/deploy_hf_space.py --space <user>/pneumoscan
```

**Streamlit Community Cloud:** create an app from this repository with main file `app.py` and Python 3.11. No secrets are required. The cloud file system is ephemeral, so history resets on restart.

## License and attribution

See [`LICENSE`](LICENSE) for full terms.

| Component | Licence |
|---|---|
| Source code | MIT |
| Trained model, documentation | CC BY 4.0 |
| `samples/` — Kermany et al. images | CC BY 4.0 (attribution in `dataset_metadata.csv`) |
| `samples/` — NIH ChestX-ray14 images | Public domain / CC0 |
| `assets/fonts/` — DejaVu Sans | DejaVu Fonts License |

**Citations**

- Kermany D., Zhang K., Goldbaum M. *Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images for Classification.* Mendeley Data, v2, 2018. doi:10.17632/rscbjbr9sj.2
- Kermany D.S. et al. *Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning.* Cell, 2018, 172(5):1122–1131.
- Wang X., Peng Y., Lu L., Lu Z., Bagheri M., Summers R.M. *ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases.* IEEE CVPR, 2017.
- Selvaraju R.R. et al. *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.* ICCV, 2017.
- Turbo colormap — A. Mikhailov, Google, 2019.

## Authors

Yzaat, Dair, Kalys, Ilimbek, Milana, Janara — university student project.

---

<sub>PneumoScan is provided for education and research only, without warranty of any kind. It is not intended for clinical use.</sub>
