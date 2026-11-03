# PIPS Health – Retinoscope Bench (proof of concept)

> **Research prototype. Not for diagnosis or clinical decisions.**
> Not developed under IEC 62304 / ISO 13485, not validated, not CDSCO-approved.
> This code is throwaway: the product software will be written from scratch under design control (from Gate 1, Feb 2027).

A small local app for the AI Retinoscope bench rig. It answers our riskiest question first:
**can a GP, with a dilated pupil, take a fundus image good enough to grade?**

What it does:

1. **Capture** a frame from any USB (UVC) camera, or **import** a JPG/PNG/TIFF.
2. **Quality gate**: five classical checks, each with a plain-language hint for the operator:
   retina in view (present, centred, not cut off), exposure, focus, vessel contrast, even illumination.
3. **DR grade** (only for gradable images) from a pluggable open-source ONNX model, ICDR scale;
   moderate NPDR or worse is flagged as referable; low-certainty results are flagged for expert over-read.
4. **Session log** with an anonymous subject code, operator and role, attempt number, and
   per-operator stats: gradable-image rate, eyes with a gradable image, attempts per eye.
5. **Expert review**: an ophthalmologist marks each image gradable or not and gives a grade.
   This measures how often the quality gate agrees with the expert, and gives labelled data.
6. **CSV export** for the grant report.

Everything runs on the laptop. Nothing is sent to the internet.

## 1. Install

Python 3.10 or newer.

```bash
git clone https://github.com/pipshealth1111-rgb/AI_Retinoscope.git
cd AI_Retinoscope/bench-poc
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Run

```bash
uvicorn app.main:app --port 8000
```

Open <http://localhost:8000> in Chrome or Edge. The camera only works on `localhost` (or https).

## 3. Install a DR model (once, needs internet)

The model is not stored in this repo.

```bash
pip install -r requirements-export.txt
python -m tools.export_model        # default: ClementP/FundusDRGrading-resnet18
```

This writes `models/dr_model.onnx` and `models/dr_model.json`. Restart the app; the header shows the model name.
Without a model the quality gate still works and the app says "No DR model installed". It never invents a grade.

Check the model before showing any numbers:

```bash
python -m tools.evaluate path/to/IDRiD/test_images labels.csv
```

### Model licence notes (checked 3 Nov 2026)

| Model | Weights licence | Notes |
|---|---|---|
| `ClementP/FundusDRGrading-resnet18` (default) | MIT | Trained on APTOS, EyePACS, IDRiD, DDR. Some of these datasets are research-only. OK for a research demo and grant application, **not** for the product. |
| `bitfount/RETFound_DR_IDRID` | CC BY-NC 4.0 | Non-commercial only. Greyscale input. |

The v1 product will use a licensed commercial DR AI (treated as SOUP), then our own model.

## 4. Bench protocol (suggested)

1. Fill in operator, role and site once; they are remembered on this laptop.
2. For each subject: enter the subject code (no names), confirm dilation, capture the right eye, then the left.
3. Retake until the gate says **Gradable** or you reach the protocol's attempt limit (we suggest 3).
4. After the session, an ophthalmologist opens **Session log** and reviews every image.
5. Export CSV.

Key PoC metric: **share of eyes with a gradable image within 3 attempts, by GP operators**.
Our kill criterion from the feasibility review: below 70% with dilation after two optical iterations.

## 5. Tuning the quality gate

Thresholds are in `app/config.py` (`QUALITY`) and listed on the About tab. They are starting values
tuned on synthetic images only. Re-tune them on the first 50–100 real bench images against the
expert's gradable/ungradable labels (aim for high agreement, and few gradable images wrongly rejected).

## 6. Data and privacy

- Images and results are stored in `data/` (SQLite + JPGs). `data/` is git-ignored: never commit it.
- Store only subject codes. Keep the code-to-person key separately under the study protocol and consent (DPDP Act 2023).
- Use **Delete** in the session log to remove a capture and its image.

## 7. Development

```bash
pip install pytest httpx onnx
python -m tools.make_test_images tests/fixtures   # synthetic images (NOT real retinas)
python -m pytest -q
```

Layout:

```
app/        FastAPI server: quality.py (gate), grader.py (ONNX model), storage.py (log), config.py
web/        single-page UI (HTML/CSS/JS, no build step). Brand tokens (teal #0F5C63, coral #E8704F) at the top of app.css; logo in web/brand/.
tools/      export_model.py, evaluate.py, make_test_images.py
tests/      unit and API tests (use a dummy ONNX model that only checks the plumbing)
```

© PIPS Health. Internal research use.
