# Cardwise — Card Type Detector & Pipeline Visualizer

Cardwise detects **Aadhaar**, **ATM / debit**, and **credit** cards from uploaded, pasted, or camera-captured photos, flattens perspective tilt via homography, visualizes edge/texture activations, masks sensitive digits on preview crops, and computes calibrated confidence scores.

## Key Features

- **Multi-pass card geometry detection** — Combines Canny edge detection, CLAHE contrast enhancement, Otsu thresholding, convex-hull approximation, and rounded-corner `minAreaRect` recovery scored against ISO/IEC 7810 ID-1 card aspect ratio (`~1.586:1`).
- **Pre-cropped & multi-orientation support** — Automatically recovers sideways and upside-down (`180°`) cards, includes manual `90°` rotation in the UI, and supports pre-cropped card screenshots (`Card fills whole image`).
- **Zero-config dual OCR engine** — Automatically discovers Tesseract (`eng` / `eng+hin`) when installed on PATH or standard Windows locations, and seamlessly falls back to **`rapidocr-onnxruntime`** out of the box when Tesseract is absent.
- **Privacy shield (digit masking)** — Transiently processes images in memory, never returns or stores raw OCR text, and automatically blurs/pixelates `4+` digit regions (card numbers, Aadhaar blocks, expiry/CVV) on preview images.
- **Pipeline visuals + interactive lightbox** — Displays `Contour Lock`, `Edge Map`, `Straightened Card`, and a fixed-filter `Feature Activation Heatmap` (Sobel + Laplacian + ReLU), with full-size lightbox inspection, keyboard navigation, and PNG download.
- **Calibrated confidence & numpy diagnostics** — Shows per-class softmax probabilities alongside optical sharpness calibration (`sharpness`, `brightness`, `contrast σ`, `edge density`, `aspect ratio`) with actionable lighting/focus hints.
- **1-click synthetic specimens & clipboard paste** — Built-in synthetic Aadhaar, Credit, and ATM/Debit demo cards (`/api/sample/{kind}`) plus `<Ctrl+V>` clipboard paste and a live camera alignment frame.

## Project Structure

```text
Minor-Project-py/
├── backend/
│   ├── __init__.py
│   └── main.py          # FastAPI endpoints, OpenCV pipeline, dual OCR & digit masking
├── frontend/
│   ├── index.html       # Responsive accessible markup + camera & lightbox modals
│   ├── style.css        # Multi-breakpoint responsive design (320px to widescreen)
│   └── app.js           # Upload, paste, camera, sample cards, lightbox & telemetry
├── tests/
│   └── test_app.py      # End-to-end API, orientation, privacy & false-positive tests
└── requirements.txt
```

## Quick Start (Windows PowerShell)

1. Open PowerShell in the project root (`Minor-Project-py`):
   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. Start the server:
   ```powershell
   uvicorn backend.main:app --reload
   ```
3. Open **http://127.0.0.1:8000** in your browser.

*(Optional)* If you also want Tesseract OCR (`eng+hin`) in addition to the built-in ONNX OCR engine, install Tesseract OCR and ensure `tesseract.exe` is on `PATH` or in `C:\Program Files\Tesseract-OCR\`.

## Running Tests

```powershell
.\.venv\Scripts\pytest -v
```

## Deploy to Railway

The repository includes a production [Dockerfile](Dockerfile), [.dockerignore](.dockerignore), and [railway.toml](railway.toml) pre-configured with English + Hindi Tesseract OCR, `rapidocr-onnxruntime`, dynamic `$PORT` binding, and `/api/health` zero-downtime checks.

### Option A — Deploy via GitHub (Recommended)
1. Commit and push this repository to GitHub.
2. Go to [railway.com](https://railway.com) → **New Project** → **Deploy from GitHub repo** and select your repository.
3. Railway automatically detects `railway.toml` and `Dockerfile`, builds the container, and verifies `/api/health`.
4. In your Railway service → **Settings** → **Networking**, click **Generate Domain** to get your public `https://<app>.up.railway.app` URL (HTTPS also enables live mobile/desktop camera access).

### Option B — Deploy via Railway CLI
```powershell
npm i -g @railway/cli
railway login
railway init
railway up
railway domain
```

> **Note:** Cardwise is an educational computer-vision demonstration, not an identity-verification or card-authenticity service.
