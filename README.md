# StegShield

StegShield is an end-to-end steganography and concealed-payload detection platform combining a **tiled spatial CNN + 5x5 KV high-pass residual ML ensemble**, classical statistical forensics, deterministic **LSB / SSB-4** payload extraction, a **FastAPI** inference & analytics dashboard backend, and a **Manifest V3 Chrome browser extension** for real-time image inspection.

---

## Key Features

- **Group-Safe Dataset Splits (`data/prepare_splits.py`)**: Enforces zero `group_id` cover/stego leakage across `train`, `val`, `test`, and `ood_test` partitions and balances Class 0 (Clean) across datasets.
- **Full-Coverage Tiled Hybrid Ensemble (`explainability/heatmap.py`)**: Scans images across `256x256` tiles (`full_coverage=True`), fuses EfficientNet CNN and 30-dim KV-residual ML predictions, localizes suspicious sub-regions, and returns stitched Grad-CAM + KV-energy PNG heatmaps.
- **Val-Calibrated Risk Bands & Low-Risk Command Suppression (`api/main.py`)**:

| Risk Score | Risk Band | Command Alert Behavior |
| --- | --- | --- |
| `0 – 40%` | **Low** | Extraction commands suppressed when no payload is extracted to prevent clean-image false positives |
| `40 – 75%` | **Medium** | Suspicious anomaly flagged; forensic indicators surfaced |
| `75 – 100%` | **High** | High-confidence steganographic payload / threat alert |

- **Forensics & Payload Extraction (`forensics/`)**:
  - `forensics/stats.py`: 5x5 KV high-pass residual features alongside classical steganographic statistics (Chi-Square, PoV parity imbalance, Fridrich RS estimate, bit-plane entropy, texture metrics).
  - `forensics/payload_extractor.py`: Real extraction for **LSB** (bit-plane 0) and **SSB-4** (bit-plane 3), explicit `unextractable_adaptive` reporting for **S-UNIWARD**, IOC tagging, and a CLI for dumping `bitplane_0.png`–`bitplane_3.png`.
- **FastAPI Backend, SQLite Store & 4-Tab Dashboard (`api/`)**: Persists scans in SQLite (`api/scan_store.py`), exports history (`?download=1`), serves Gap 4 (PSNR Trap), Gap 2 (Texture Tiers), and Gap 5 (CSM / JPEG QF) benchmark tables and plots (`/artifacts/plot/psnr_vs_auc.png`, `/artifacts/plot/gap_comparison.png`), and renders `/dashboard` and `/demo`.
- **Manifest V3 Chrome Extension (`extension/`)**: Inspects uploaded files, right-click images, and page/`blob:` captures against the FastAPI backend.

---

## Project Layout

    StegShield/
    ├── config.py                     # Central paths, dataset roles, classes & thresholds
    ├── data/
    │   ├── __init__.py
    │   └── prepare_splits.py         # Group-safe train/val/test/ood_test split generator
    ├── models/
    │   ├── __init__.py
    │   ├── dataset.py                # Quality-factor-aware dataset & D4 dihedral augmentations
    │   ├── efficientnet_stego.py     # Dual-head CNN detector + ALASKA2 weighted AUC
    │   ├── train.py                  # CNN trainer & validation threshold calibration
    │   └── train_residual_ml.py      # Balanced 30-dim KV-residual ML trainer
    ├── forensics/
    │   ├── __init__.py
    │   ├── stats.py                  # 5x5 KV residual & classical statistical forensics
    │   └── payload_extractor.py      # LSB / SSB-4 extractor, S-UNIWARD handler & CLI
    ├── explainability/
    │   ├── __init__.py
    │   └── heatmap.py                # Full-resolution tile scoring & Grad-CAM heatmaps
    ├── evaluation/
    │   ├── __init__.py
    │   ├── evaluate.py               # Test/OOD evaluation & PSNR/SSIM metrics
    │   ├── texture_clustering.py     # Low/Medium/High texture tier clustering
    │   ├── calibrate_tiled.py        # Val-only tiled ensemble threshold calibration
    │   └── gap_benchmark.py          # 4-detector Gap 2/4/5 benchmarks & plots
    ├── api/
    │   ├── __init__.py
    │   ├── scan_store.py             # SQLite + artifact capture store
    │   ├── dashboard_html.py         # 4-tab Forensic Dashboard UI
    │   └── main.py                   # FastAPI app, /demo, /dashboard & /extension.zip
    ├── extension/                    # Unpacked Chrome extension (Manifest V3)
    ├── artifacts/                    # Saved thresholds, benchmark CSVs & evaluation plots
    ├── tests/
    │   ├── __init__.py
    │   └── test_pipeline.py          # Automated 16-check verification suite
    ├── requirements.txt
    └── README.md

---

## 1. Virtual Environment Setup

Python **3.10+** is recommended. Create and activate an isolated virtual environment, then install dependencies:

### Linux / macOS / GitHub Codespaces

    python3 -m venv .venv
    source .venv/bin/activate
    pip install --upgrade pip
    pip install -r requirements.txt

*(On CPU-only environments like GitHub Codespaces, install CPU-only PyTorch first to save ~4 GB of disk space: `pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu`.)*

### Windows (PowerShell)

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    pip install -r requirements.txt

---

## 2. Quick Demo Using Pretrained Weights (No Training Required)

1. Download the 3 model weight files from the [`v1.0.0-weights` GitHub Release](https://github.com/madhumitha86/StegShield/releases/tag/v1.0.0-weights) and place them inside `artifacts/`:
   - `artifacts/efficientnet_b2_stegshield.pth`
   - `artifacts/residual_ml_model.joblib`
   - `artifacts/kv_residual_model.joblib`
2. Start the FastAPI server:

    uvicorn api.main:app --host 127.0.0.1 --port 8000

3. Open `http://127.0.0.1:8000/dashboard`, `http://127.0.0.1:8000/demo`, or `http://127.0.0.1:8000/docs`.

---

## 3. Dataset Configuration, Training & Benchmarking From Scratch

Place your published datasets under `STEGSHIELD_DATA_DIR` (e.g., `stego_images_dataset/`, `bossbase_s_uniward/`, `digital_steganography/`, `reveal/`, `alaska2/`):

    export STEGSHIELD_DATA_DIR="$(pwd)/data/published"

    # 1. Generate group-safe splits
    PYTHONPATH=. python data/prepare_splits.py --data-dir "$STEGSHIELD_DATA_DIR"

    # 2. Train Spatial CNN (use --epochs 3 on CPU-only machines)
    PYTHONPATH=. python models/train.py --epochs 15 --batch-size 32

    # 3. Train 5x5 KV-Residual ML model
    PYTHONPATH=. python models/train_residual_ml.py

    # 4. Calibrate Tiled Hybrid Ensemble thresholds strictly on split == "val"
    PYTHONPATH=. python evaluation/calibrate_tiled.py --manifest data/splits.csv

    # 5. Run 4-detector Gap 2/4/5 benchmarks & generate plots
    PYTHONPATH=. python evaluation/gap_benchmark.py --manifest data/splits.csv

---

## 4. Running the API Server & Endpoints

    uvicorn api.main:app --host 127.0.0.1 --port 8000

| Method & Path | Description |
| --- | --- |
| `GET /health` | Service readiness (`model_loaded`, `residual_ml_loaded`, `tiling_enabled`, `thresholds`) |
| `POST /analyze` | Multipart image analysis (`file`, optional `source_type`, `source_url`, `page_url`) |
| `GET /demo` & `GET /demo/gallery` | Interactive demo gallery across Clean, Classical, and Adaptive classes |
| `GET /demo/image/{idx}` | Serves demo sample image (`200` valid, `404` out-of-range) |
| `GET /api/scans` / `DELETE /api/scans` | List (`?download=1` export) or clear stored scan captures |
| `GET /api/metrics` & `GET /artifacts/metrics.json` | Evaluation metrics (`gap_benchmark`, `texture_auc`, `csm_qf`) |
| `GET /artifacts/plot/{name}` | Serves `psnr_vs_auc.png` or `gap_comparison.png` |
| `GET /dashboard` | 4-tab StegShield Forensic Dashboard |
| `GET /extension.zip` | Downloadable Chrome extension zip |

---

## 5. Forensics Payload Extractor CLI

    PYTHONPATH=. python -m forensics.payload_extractor --input path/to/image.png --save-bitplanes ./bitplanes_out

---

## 6. Loading the Chrome Extension (`extension/`)

1. Start the FastAPI backend (`uvicorn api.main:app --host 127.0.0.1 --port 8000`).
2. Download and unzip `/extension.zip` from the running server (or use the `extension/` folder from the repo).
3. Open Chrome -> `chrome://extensions/` -> enable **Developer mode** -> click **Load unpacked** -> select `extension/`.
4. In the extension popup:
   - For local runs, keep `http://127.0.0.1:8000`.
   - For GitHub Codespaces, set port `8000` visibility to **Public** in the **Ports** tab and paste your `https://...-8000.app.github.dev` URL into the **Endpoint URL** field, then click **Save**.

---

## 7. Automated Test Suite (`pytest`)

Run all **16 checks** in `tests/test_pipeline.py`:

    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. pytest -v -p no:cacheprovider tests/test_pipeline.py
