# IDeve

**IDeve** is a modular campus identity-card screening application built with **Streamlit, OpenCV, EasyOCR, Pillow, NumPy, and Supabase PostgreSQL**. It enables campus security staff, examination invigilators, and event organisers to screen uploaded ID card images using local OCR extraction, Supabase institutional registry verification, practical image-quality and layout checks, and a transparent three-way rule-based decision engine.

> **Important Notice:** IDeve is a prototype screening tool. Human verification is required before making adverse identity or access decisions.

---

## Live System Screenshots

### 1. ID Upload, Document Preview, 5-Step Pipeline & Provisional Classification
![Upload, Document Preview, and GENUINE Classification](docs/screenshots/01_upload_and_classification.png)

### 2. Decision Evidence & Local EasyOCR Extracted Fields (with Confidence Scores)
![Decision Evidence and Extracted ID Fields](docs/screenshots/02_extracted_fields.png)

### 3. Live Supabase PostgreSQL Institutional Database Verification
![Supabase PostgreSQL Verification Result](docs/screenshots/03_supabase_verification.png)

### 4. OpenCV Image-Quality, Geometry & Reference Template Checks
![Image Quality and Template Checks](docs/screenshots/04_visual_analysis.png)

### 5. Card Boundary Detection Overlay, Preprocessed OCR Copy & Pipeline Step Timings
![Preprocessing Overlay and Pipeline Timings](docs/screenshots/05_preprocessing_and_trace.png)

---

## Key Capabilities

- **Upload Validation & OpenCV Preprocessing (`ideve/image_preprocess.py`)**
  - Accepts `JPG`, `JPEG`, and `PNG` up to `10 MB`; verifies file decode integrity and image dimensions in memory.
  - Applies EXIF orientation correction, aspect-preserving resizing, mild edge-preserving denoising, gentle CLAHE contrast enhancement, optional deskew, and multi-channel card-boundary detection with perspective correction.
- **Local OCR & Structured Field Extraction (`ideve/ocr_service.py`, `ideve/field_parser.py`)**
  - Uses a singleton **EasyOCR** reader (English, CPU) initialized once at app startup.
  - Extracts `Student/Staff ID`, `Full Name`, `Department`, `Institution`, and `Validity Date` with per-field confidence scores.
  - Marks absent or low-confidence (`< 60%`) fields as `UNKNOWN` rather than guessing.
- **Supabase PostgreSQL Primary Database (`ideve/supabase_client.py`, `ideve/registry.py`, `supabase/schema.sql`)**
  - Powered by the official Python `supabase` client across three relational PostgreSQL tables:
    - `students`: Authoritative student/staff records (`student_id TEXT PRIMARY KEY` preserves leading zeros such as `00412`).
    - `issued_ids`: Issued campus ID cards linked to `students` with `card_number`, `valid_until`, `status` (`active`, `expired`, `revoked`, `inactive`), and `revocation_reason`.
    - `verification_logs`: Privacy-preserving screening audit trail recording classification, triggered rules, SHA-256 hash of queried IDs, and operator manual-review status (never raw OCR dumps or uploaded image bytes).
  - Enforces **Row Level Security (RLS)** on all tables, revoking anonymous public access and keeping `SUPABASE_SERVICE_ROLE_KEY` strictly on the backend in `.env`.
- **Explainable Image-Quality & Template Checks (`ideve/image_checks.py`, `ideve/template_checks.py`)**
  - Blur & sharpness (Laplacian variance), resolution assessment, glare/overexposure detection, card boundary & aspect ratio, skew & cropping, and optional reference template layout alignment (`data/card_template.json`).
  - Visual anomalies are presented explicitly as supporting indicators, never standalone proof of forgery.
- **Deterministic Three-Way Decision Engine (`ideve/decision_engine.py`)**
  - **GENUINE (Green):** Authoritative active registry match, required extracted fields agree, image quality is adequate, and no critical contradiction or unresolved warning exists.
  - **SUSPICIOUS (Amber):** Missing database record, expired/inactive record, insufficient OCR confidence, poor image quality, unavailable registry, or non-conclusive visual/template anomalies.
  - **FAKE (Red):** Strong authoritative contradiction — explicitly revoked record (with high-confidence ID read) or confirmed high-confidence ID-to-person contradiction.
  - **Safety Guardrails:** Never classifies a card as `FAKE` solely because it is absent from the database, expired, blurred/cropped, unreadable by OCR, or flagged by a single visual heuristic.

---

## Project Structure

```text
IDeve/
├── app.py                              # Streamlit web application (`streamlit run app.py`)
├── requirements.txt                    # Python dependencies (including supabase & python-dotenv)
├── .env.example                        # Template for backend Supabase environment variables
├── README.md                           # Documentation & Supabase setup guide
├── docs/
│   └── screenshots/                    # Live application screenshots embedded in README
├── supabase/
│   ├── schema.sql                      # PostgreSQL tables (students, issued_ids, verification_logs) + RLS
│   └── seed.sql                        # Synthetic demo seed SQL
├── data/
│   ├── demo_registry.csv               # Synthetic institutional records seed CSV
│   ├── card_template.json              # Configurable campus ID template spec
│   └── samples/                        # Synthetic demo ID cards (7 scenarios)
├── scripts/
│   ├── seed_supabase.py                # Verifies Supabase connection & seeds demo records from CSV
│   ├── generate_demo_assets.py         # Regenerates synthetic demo ID card images
│   └── warmup_ocr.py                   # Pre-downloads EasyOCR weights into .models/easyocr
├── ideve/
│   ├── __init__.py
│   ├── config.py                       # Centralized thresholds, paths, regexes, table names
│   ├── schemas.py                      # Structured pipeline dataclasses & enums
│   ├── supabase_client.py              # Backend Supabase client & connectivity verification
│   ├── image_preprocess.py             # Validation & OpenCV preprocessing
│   ├── image_checks.py                 # Blur, resolution, glare, geometry & skew checks
│   ├── template_checks.py              # Optional reference template layout checks
│   ├── ocr_service.py                  # Cached EasyOCR wrapper
│   ├── field_parser.py                 # Line grouping, label/regex parsing & normalisation
│   ├── registry.py                     # Supabase PostgreSQL CRUD, verification & audit logging
│   ├── decision_engine.py              # Priority-ordered GENUINE / SUSPICIOUS / FAKE rules
│   └── pipeline.py                     # End-to-end orchestration (`analyse_id`)
└── tests/
    ├── test_validation_and_preprocess.py
    ├── test_normalization_and_parser.py
    ├── test_registry.py
    ├── test_image_and_template_checks.py
    ├── test_decision_engine.py
    └── test_end_to_end.py
```

---

## Installation & Supabase Setup

### 1. Create a virtual environment and install dependencies (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

*(If PowerShell blocks script activation or Windows Smart App Control blocks `pip.exe`, run `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` directly.)*

### 2. Provision the Supabase PostgreSQL Schema & RLS Policies

1. Create or open your project in the [Supabase Dashboard](https://supabase.com/dashboard).
2. Navigate to **SQL Editor → New Query**.
3. Paste and run the full contents of [`supabase/schema.sql`](supabase/schema.sql).
   - Creates `public.students`, `public.issued_ids`, and `public.verification_logs`.
   - Creates indexes and automatic `updated_at` triggers.
   - Enables **Row Level Security (RLS)** on all three tables, revokes direct `anon` access, grants read-only/audit policies to `authenticated`, and reserves full registry write permissions for the backend `service_role`.

### 3. Configure Backend Environment Variables (`.env`)

Copy `.env.example` to `.env` (already gitignored) and fill in your Supabase credentials from **Project Settings → API**:

```env
SUPABASE_URL=https://<your-project-ref>.supabase.co
SUPABASE_SERVICE_ROLE_KEY=<your-backend-service-role-key>
IDEVE_ENABLE_VERIFICATION_LOGS=true
```

> **Security Warning:** Never hardcode keys in source code, never commit `.env`, and never expose `SUPABASE_SERVICE_ROLE_KEY` to client-side JavaScript or browser bundles.

### 4. Seed Synthetic Demo Records into Supabase

Either run [`supabase/seed.sql`](supabase/seed.sql) in the Supabase SQL Editor, or run the Python seeder script from the project root:

```powershell
python scripts/seed_supabase.py
```

### 5. Pre-warm EasyOCR Weights (optional — downloaded automatically on first run)

```powershell
python scripts/warmup_ocr.py
```

### 6. Launch the IDeve Web Application

```powershell
python -m streamlit run app.py
```

*(Or without venv activation: `.\.venv\Scripts\python.exe -m streamlit run app.py`)*

### 7. Run Automated Tests

```powershell
python -m pytest -v
```

- Core validation, preprocessing, OCR extraction, visual/template checks, pure registry comparison logic, and decision-engine tests always execute offline.
- Live Supabase CRUD and full end-to-end Supabase verification tests execute automatically once `.env` credentials are configured and tables are seeded (and are explicitly reported as skipped otherwise — never mocked).

---

## Included Synthetic Demo Scenarios

All sample images live in `data/samples/` and can also be loaded directly inside the web UI:

| Sample File | Expected Outcome (with Supabase seeded) | What It Demonstrates |
|---|---|---|
| `genuine_STU001.png` | **GENUINE** | Active student record (`STU-001`, Aarav Menon), crisp image, matching template |
| `suspicious_unknown_STU999.png` | **SUSPICIOUS** | ID `STU-999` absent from Supabase registry; absence is not proof of forgery |
| `fake_conflict_STU002.png` | **FAKE** | High-confidence ID-to-person contradiction (`STU-002` belongs to Diya Kapoor, card shows Kabir Malhotra) |
| `fake_revoked_STU004.png` | **FAKE** | High-confidence match to explicitly `revoked` record (`STU-004`) |
| `suspicious_expired_STU005.png` | **SUSPICIOUS** | Record `STU-005` is `expired` (invalid for access, not automatically forged) |
| `suspicious_blurry_STU001.png` | **SUSPICIOUS** | Heavy blur & glare on valid card; poor image quality never triggers `FAKE` |
| `genuine_leading_zero_00412.png` | **GENUINE** | Leading-zero ID preservation (`00412`, Rohan Kulkarni) |

---

## Privacy, Security & Research Boundaries

- **Local Image & OCR Processing:** OpenCV preprocessing, visual checks, and EasyOCR inference execute locally; uploaded ID card images are never sent to external APIs or written to disk by default.
- **Privacy-Safe Audit Logs:** `verification_logs` stores classification results, rule IDs, check summaries, and a SHA-256 hash of queried IDs rather than raw OCR text, names, or image bytes.
- **FakeIDet2 Research Context:** Informed by *Muñoz-Haro et al. (2025), "Privacy-Aware Detection of Fake Identity Documents (FakeIDet2)," arXiv:2508.11716v1*, whose patch-based DINOv2 + AdaFace + multi-head self-attention fusion architecture is documented as a future enhancement path once representative consented campus-card data and identity-disjoint validation are available. This prototype does not use an untrained deep model to classify fakes and does not claim benchmark metrics from FakeIDet2 transfer to campus ID cards.
