# StegShield

StegShield is an end-to-end steganography and concealed-payload detection platform combining a **tiled spatial CNN + KV high-pass residual ML ensemble**, classical statistical forensics, deterministic **LSB / SSB-4** payload extraction, a **FastAPI** inference & analytics dashboard backend, and a **Chrome browser extension** for real-time image inspection.

---

## Key Features

- **Group-Safe Dataset Splits (`prepare_splits.py`)**: Enforces zero cover/stego group leakage across `train`, `val`, and `test` partitions and preserves Class 0 (Clean) diversity across both `stego_images_dataset` and `bossbase_s_uniward`.
- **Full-Coverage Tiled Ensemble Inference**: Scans images across 256×256 tiles (`full_coverage=True`), fuses CNN and KV residual ML predictions, localizes suspicious sub-regions, and returns a stitched PNG heatmap matching exact image dimensions for images up to `1024px`.
- **Calibrated Risk Bands & Low-Risk Command Suppression**:
  | Risk Score | Risk Band | Command Alert Behavior |
  | :--- | :--- | :--- |
  | `0 – 40` | **Low** | Suspicious command alerts suppressed to prevent clean-image false positives |
  | `40 – 75` | **Medium** | Suspicious anomaly flagged; forensic indicators surfaced |
  | `75 – 100` | **High** | High-confidence steganographic payload / threat alert |
- **Forensics & Payload Extraction (`forensics/`)**:
  - `forensics/stats.py`: KV 5×5 high-pass residual features alongside classical steganographic statistics (Chi-square, RS/SPA, bitplane entropy).
  - `forensics/payload_extractor.py`: Real extraction for **LSB** (bitplane 0) and **SSB-4** (bitplane 3 / 4th bit), explicit `unextractable_adaptive` reporting for **S-UNIWARD** adaptive embeddings, and a CLI for dumping `bitplane_0.png`–`bitplane_3.png`.
- **FastAPI Backend, Scan Store & Dashboard (`api/main.py`)**: Persists scans with `blob_preview` thumbnails, exports history (`?download=1`), serves benchmark tables (`gap_benchmark`, `texture_auc`, `csm_qf` with `tiled_ensemble_weighted_auc`) and diagnostic plots (`/artifacts/plot/psnr_vs_auc.png`), and renders the interactive `/dashboard`.
- **Chrome Extension (`extension/`)**: Inspects browser images against the local FastAPI backend with CORS support for `chrome-extension://*`, `http://localhost:3000`, and `http://127.0.0.1:8000`.

---

## Project Layout

```text
StegShield/
├── prepare_splits.py           # Group-safe train/val/test split generator
├── train_cnn.py                # Spatial CNN steganalysis trainer
├── train_residual_ml.py        # KV high-pass residual ML model trainer
├── calibrate.py                # Probability calibration & ensemble/risk-band alignment
├── benchmark.py                # GAP, texture AUC, CSM/QF benchmarks & PSNR-vs-AUC plots
├── api/
│   └── main.py                 # FastAPI app, scan store, demo gallery & dashboard
├── forensics/
│   ├── stats.py                # KV residual & classical statistical forensics
│   └── payload_extractor.py    # LSB / SSB-4 extractor, S-UNIWARD handler & bitplane CLI
├── extension/                  # Unpacked Chrome extension (Manifest V3)
├── artifacts/                  # Saved checkpoints, calibration params, metrics & plots
├── tests/
│   ├── __init__.py
│   └── test_pipeline.py        # Automated 16-check verification suite
├── requirements.txt
└── README.md
```

---

## 1. Virtual Environment Setup

Python **3.10+** is recommended. Create and activate an isolated virtual environment, then install dependencies:

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Windows (Command Prompt)

```cmd
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## 2. Dataset Configuration (`STEGSHIELD_DATA_DIR`) & Splits

Point `STEGSHIELD_DATA_DIR` to the root directory containing your StegShield datasets:

```text
$STEGSHIELD_DATA_DIR/
├── stego_images_dataset/    # Clean covers + LSB / SSB-4 spatial stego images
└── bossbase_s_uniward/      # BOSSBase 512x512 covers + S-UNIWARD adaptive stego images
```

### Set `STEGSHIELD_DATA_DIR`

**Linux / macOS:**

```bash
export STEGSHIELD_DATA_DIR="/path/to/stegshield_datasets"
```

**Windows (PowerShell):**

```powershell
$env:STEGSHIELD_DATA_DIR = "C:\path\to\stegshield_datasets"
```

### Generate Group-Safe Splits

Run `prepare_splits.py` to build leakage-free `train`, `val`, and `test` manifests grouped by cover image identity:

```bash
python prepare_splits.py
```

This guarantees:
- Zero shared cover/stego groups across `train`, `val`, and `test`.
- Balanced Class 0 (Clean) representation across both `stego_images_dataset` and `bossbase_s_uniward` when present.

---

## 3. Training, Calibration & Benchmarking

Run the modeling pipeline in order after splits are generated (append `--help` to any script to inspect optional CLI overrides such as batch size, epochs, or device):

### 1. Train the Spatial CNN Detector

```bash
python train_cnn.py
```

### 2. Train the KV Residual ML Model

```bash
python train_residual_ml.py
```

### 3. Calibrate Ensemble Probabilities & Risk Bands

Fits temperature/probability calibration and aligns fused ensemble scores with the `0–40` (Low), `40–75` (Medium), and `75–100` (High) risk bands:

```bash
python calibrate.py
```

### 4. Run Evaluation Benchmarks & Generate Plots

Evaluates the tiled weighted ensemble and writes `gap_benchmark`, `texture_auc`, and `csm_qf` tables (including `tiled_ensemble_weighted_auc`) plus diagnostic plots such as `artifacts/plot/psnr_vs_auc.png`:

```bash
python benchmark.py
```

---

## 4. Running the API Server & Dashboard

Launch the FastAPI service locally with Uvicorn:

```bash
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Once running, open the interactive dashboard at:

- **Dashboard**: `http://127.0.0.1:8000/dashboard`
- **OpenAPI Docs**: `http://127.0.0.1:8000/docs`

### Quick Health Check

```bash
curl http://127.0.0.1:8000/health
```

Expected response includes `"model_loaded": true`, `"residual_ml_loaded": true`, and `"tiling_enabled": true`.

### Core API Endpoints

| Method & Path | Description |
| :--- | :--- |
| `GET /health` | Service readiness (`model_loaded`, `residual_ml_loaded`, `tiling_enabled`) |
| `POST /analyze` | Multipart image analysis (`file`, optional `blob_preview`), returning risk score/band, `tile_analysis`, stitched PNG heatmap, forensics stats, and payload extraction |
| `GET /demo/gallery` | Lists curated demo images across Clean (`stego_images_dataset` + `bossbase_s_uniward`), Classical, and Adaptive classes |
| `GET /demo/image/{index}` | Serves demo image by index (`200` valid, `404` out-of-range) |
| `GET /api/scans` | Lists stored scans (including `blob_preview`); pass `?download=1` to export as an attachment |
| `DELETE /api/scans` | Clears the scan history store |
| `GET /api/metrics` | Returns evaluation metrics (`gap_benchmark`, `texture_auc`, `csm_qf` with `tiled_ensemble_weighted_auc`) |
| `GET /dashboard` | Renders the StegShield web dashboard |
| `GET /artifacts/plot/psnr_vs_auc.png` | Serves the generated PSNR-vs-AUC evaluation plot |

---

## 5. Forensics Payload Extractor CLI

Run the payload extractor directly from the command line to print structured extraction JSON and save extracted bitplanes (`bitplane_0.png` through `bitplane_3.png`):

```bash
python -m forensics.payload_extractor --input path/to/image.png --save-bitplanes ./bitplanes_out
```

---

## 6. Loading the Chrome Extension (`extension/`)

1. Make sure the StegShield backend is running at `http://127.0.0.1:8000`:
   ```bash
   uvicorn api.main:app --host 127.0.0.1 --port 8000
   ```
2. Open Google Chrome and navigate to `chrome://extensions/`.
3. Enable **Developer mode** using the toggle in the top-right corner.
4. Click **Load unpacked**.
5. Select the `extension/` directory inside your StegShield repository.
6. Pin the **StegShield** extension from the Chrome toolbar. Scanned images (along with `blob_preview` thumbnails) are sent to `http://127.0.0.1:8000` and appear automatically in `http://127.0.0.1:8000/dashboard`.

---

## 7. Running the Automated Test Suite (`pytest`)

Run all **16 checks** in `tests/test_pipeline.py` using `pytest`:

```bash
pytest -v
```

Or target the pipeline suite explicitly:

```bash
pytest tests/test_pipeline.py -v
```

### Verification Coverage (16 Checks)

| # | Test Case | Verification Scope |
| :-: | :--- | :--- |
| 1 | `test_splits_zero_group_leakage` | Zero cover/stego group (and filepath) overlap across `train`/`val`/`test` |
| 2 | `test_health_endpoint` | `GET /health` asserts `model_loaded`, `residual_ml_loaded`, `tiling_enabled` |
| 3 | `test_analyze_endpoint_schema` | Full `/analyze` response schema, `tile_analysis`, stitched PNG matching dimensions (`<=1024px`) |
| 4–6 | `test_cors_headers_allowed_origins` (×3) | CORS allow headers for `chrome-extension://abcdefghijklmnop`, `http://localhost:3000`, `http://127.0.0.1:8000` |
| 7 | `test_demo_gallery_endpoint` | `GET /demo/gallery` returns populated demo metadata |
| 8 | `test_demo_image_valid_and_out_of_range` | `GET /demo/image/0` returns `200` image; `GET /demo/image/999` returns `404` |
| 9 | `test_forensics_stats_kv_and_classical` | `forensics.stats` finite KV residual and classical features distinguish clean vs perturbed images |
| 10 | `test_payload_extractor_lsb_ssb4_and_suniward` | Real LSB & SSB-4 extraction plus `unextractable_adaptive` for S-UNIWARD |
| 11 | `test_scan_store_blob_preview_and_dashboard_endpoints` | `POST` `blob_preview`, `GET /api/scans`, `?download=1`, `/api/metrics`, `/dashboard`, `/artifacts/plot/psnr_vs_auc.png`, `DELETE /api/scans` |
| 12 | `test_tiled_scanning_detects_bottom_right_payload` | Bottom-right `[256:512, 256:512]` perturbation on `512×512` cover yields 4 tiles, `full_coverage=True`, `(512, 512)` heatmap, BR score > TL score |
| 13 | `test_risk_score_band_alignment_and_low_risk_command_suppression` | `0–40` / `40–75` / `75–100` band mapping and Low-risk command suppression |
| 14 | `test_payload_extractor_cli_saves_bitplanes` | `python -m forensics.payload_extractor --input ... --save-bitplanes` writes `bitplane_0.png`..`bitplane_3.png` and prints JSON |
| 15 | `test_demo_clean_diversity` | Class 0 in `/demo/gallery` includes both `stego_images_dataset` and `bossbase_s_uniward` when present |
| 16 | `test_api_metrics_includes_tiled_ensemble_columns` | `tiled_ensemble_weighted_auc` present with valid AUCs in `gap_benchmark`, `texture_auc`, and `csm_qf` |
