"""Settings for the bench prototype. Override with environment variables or edit here."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("RETINO_DATA_DIR", ROOT / "data"))
MODELS_DIR = Path(os.environ.get("RETINO_MODELS_DIR", ROOT / "models"))
WEB_DIR = ROOT / "web"

APP_NAME = "PIPS Retinoscope Bench"
APP_VERSION = "0.1.0-poc"
DISCLAIMER = "Research prototype. Not for diagnosis or clinical decisions."

# Image-quality thresholds. Starting values; tune them on the first bench
# images against an ophthalmologist's gradable / ungradable labels
# (the Review column in the session log exists for exactly that).
QUALITY = {
    "fov_red_threshold": 25,      # red-channel level that separates retina from the dark surround
    "fov_min_area": 0.20,         # retina must cover at least 20% of the frame
    "fov_min_fill": 0.80,         # lit share of the retinal circle (inside the frame)
    "fov_min_inside": 0.80,       # share of the retinal circle inside the frame (some top/bottom crop is normal)
    "fov_max_offset": 0.15,       # centre offset as a share of the short image side
    "exposure_mean_min": 35,
    "exposure_mean_max": 190,
    "max_saturated": 0.03,        # share of FOV pixels at 250+ in any channel
    "max_dark": 0.25,             # share of FOV pixels at 15 or below
    "focus_min": 12.0,            # variance of Laplacian (green), at 768 px width
    "contrast_min": 2.0,          # mean black-hat response (vessel visibility)
    "uniformity_min": 0.45,       # darkest / brightest of 8 sectors of the retina (smoothed)
}

# ICDR (International Clinical Diabetic Retinopathy) scale
ICDR_GRADES = [
    "No apparent DR",
    "Mild NPDR",
    "Moderate NPDR",
    "Severe NPDR",
    "Proliferative DR",
]
REFERABLE_FROM_GRADE = 2  # moderate NPDR or worse = referable
