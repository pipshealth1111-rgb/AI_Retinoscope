"""Image-quality gate for fundus photographs.

Classical, deterministic checks (no AI). Each check returns a value, the
threshold it was compared against, pass/fail, and a plain-language hint the
operator can act on. Thresholds live in config.py so they can be tuned on
bench data.

RESEARCH PROTOTYPE - NOT FOR DIAGNOSIS.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np

from .config import QUALITY

WORK_WIDTH = 768  # analyse at a fixed size so thresholds do not depend on sensor resolution


@dataclass
class Check:
    key: str
    label: str
    value: float
    threshold: str
    passed: bool
    hint: str


def _to_work(img_bgr: np.ndarray) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    scale = WORK_WIDTH / float(w)
    return cv2.resize(img_bgr, (WORK_WIDTH, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)


def fov_mask(img_bgr: np.ndarray) -> np.ndarray:
    """Return a uint8 mask (0/255) of the illuminated circular field of view."""
    red = img_bgr[:, :, 2]
    blur = cv2.GaussianBlur(red, (0, 0), 3)
    _, mask = cv2.threshold(blur, QUALITY["fov_red_threshold"], 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n <= 1:
        return np.zeros_like(mask)
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    out = np.where(labels == biggest, 255, 0).astype(np.uint8)
    # fill holes (dark lesions / vessels inside the disc)
    contours, _ = cv2.findContours(out, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(out)
    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    return filled


def fov_bbox(img_bgr: np.ndarray) -> tuple[int, int, int, int] | None:
    """Bounding box (x, y, w, h) of the FOV in full-resolution coordinates."""
    work = _to_work(img_bgr)
    m = fov_mask(work)
    pts = cv2.findNonZero(m)
    if pts is None:
        return None
    x, y, w, h = cv2.boundingRect(pts)
    s = img_bgr.shape[1] / float(work.shape[1])
    return int(x * s), int(y * s), int(w * s), int(h * s)


def assess(img_bgr: np.ndarray) -> dict:
    """Run every check. Returns {'gradable': bool, 'score': 0-100, 'checks': [...]}."""
    q = QUALITY
    work = _to_work(img_bgr)
    mask = fov_mask(work)
    area_frac = float(np.count_nonzero(mask)) / mask.size
    checks: list[Check] = []

    # 1. Field of view: retina present, round, centred and not cut off by the frame
    circ, inside_frac, offset = 0.0, 0.0, 1.0
    circle = None
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        c = max(contours, key=cv2.contourArea)
        (ccx, ccy), rad = cv2.minEnclosingCircle(c)
        circle = (ccx, ccy, rad)
        disc = np.zeros_like(mask)
        cv2.circle(disc, (int(ccx), int(ccy)), int(rad), 255, -1)
        full_area = np.pi * rad * rad
        inside_frac = float(np.count_nonzero(disc)) / full_area if full_area else 0.0
        circ = float(cv2.contourArea(c)) / max(float(np.count_nonzero(disc)), 1.0)
        h, w = mask.shape
        offset = float(np.hypot(ccx - w / 2, ccy - h / 2) / min(h, w))
    fov_ok = (area_frac >= q["fov_min_area"] and circ >= q["fov_min_fill"]
              and inside_frac >= q["fov_min_inside"] and offset <= q["fov_max_offset"])
    if fov_ok:
        hint = "Retina fills the view."
    elif area_frac < q["fov_min_area"]:
        hint = "Retina not found or too small. Move closer, align with the pupil, and check dilation."
    elif inside_frac < q["fov_min_inside"] or offset > q["fov_max_offset"]:
        hint = "Retina is off-centre or cut off by the frame edge. Re-centre the camera on the pupil."
    else:
        hint = "Part of the retina is dark or shadowed. Centre on the pupil; eyelid or lashes may block the light."
    checks.append(Check(
        "fov", "Retina in view", round(area_frac * 100, 1),
        f"area >= {q['fov_min_area'] * 100:.0f}% (is {area_frac * 100:.0f}%), lit {circ:.2f}/{q['fov_min_fill']}, "
        f"in frame {inside_frac:.2f}/{q['fov_min_inside']}, offset {offset:.2f}/{q['fov_max_offset']}",
        fov_ok, hint,
    ))

    if not np.any(mask) or circle is None:
        return _result(checks, failed_early=True)

    inner = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
    if not np.any(inner):
        inner = mask
    sel = inner > 0
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    green = work[:, :, 1]

    # 2. Exposure: mean brightness and clipping inside the FOV
    mean_l = float(gray[sel].mean())
    sat = float(np.mean(work[sel].max(axis=1) >= 250))
    dark = float(np.mean(gray[sel] <= 15))
    exp_ok = q["exposure_mean_min"] <= mean_l <= q["exposure_mean_max"] and sat <= q["max_saturated"] and dark <= q["max_dark"]
    if exp_ok:
        hint = "Exposure is fine."
    elif mean_l > q["exposure_mean_max"] or sat > q["max_saturated"]:
        hint = "Too bright or glare. Lower LED power or exposure, and check for corneal reflex."
    else:
        hint = "Too dark. Raise LED power or exposure, or wait for full dilation."
    checks.append(Check(
        "exposure", "Exposure", round(mean_l, 1),
        f"mean {q['exposure_mean_min']}-{q['exposure_mean_max']}, saturated <= {q['max_saturated'] * 100:.0f}% (is {sat * 100:.1f}%), dark <= {q['max_dark'] * 100:.0f}% (is {dark * 100:.1f}%)",
        exp_ok, hint,
    ))

    # 3. Focus: variance of Laplacian on the green channel, inside the FOV
    lap = cv2.Laplacian(cv2.GaussianBlur(green, (3, 3), 0), cv2.CV_64F)
    focus = float(lap[sel].var())
    focus_ok = focus >= q["focus_min"]
    checks.append(Check(
        "focus", "Focus", round(focus, 1), f">= {q['focus_min']}", focus_ok,
        "Vessels are sharp." if focus_ok else "Image is blurred. Refocus, and ask the patient to hold still and not blink.",
    ))

    # 4. Contrast: vessel visibility via morphological black-hat on green channel
    bh = cv2.morphologyEx(green, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    contrast = float(bh[sel].mean())
    con_ok = contrast >= q["contrast_min"]
    checks.append(Check(
        "contrast", "Vessel contrast", round(contrast, 2), f">= {q['contrast_min']}", con_ok,
        "Vessels are clearly visible." if con_ok else "Vessels faint or washed out. Check for haze, cataract or a smudged lens.",
    ))

    # 5. Illumination uniformity: 8 sectors of the full retinal circle (dark parts count too)
    ccx, ccy, rad = circle
    region = np.zeros_like(mask)
    cv2.circle(region, (int(ccx), int(ccy)), int(rad * 0.9), 255, -1)
    smooth = cv2.GaussianBlur(gray, (0, 0), 15)
    yy, xx = np.nonzero(region)
    ang = (np.arctan2(yy - ccy, xx - ccx) + np.pi) / (2 * np.pi) * 8
    sector = np.clip(ang.astype(int), 0, 7)
    vals = smooth[yy, xx].astype(np.float64)
    means = [vals[sector == k].mean() for k in range(8) if np.any(sector == k)]
    unif = float(min(means) / max(means)) if means and max(means) > 0 else 0.0
    uni_ok = unif >= q["uniformity_min"]
    checks.append(Check(
        "uniformity", "Even illumination", round(unif, 2), f">= {q['uniformity_min']}", uni_ok,
        "Light is even." if uni_ok else "One side is dark. Centre the camera on the pupil; the eyelid or lashes may be in the way.",
    ))

    return _result(checks)


def _result(checks: list[Check], failed_early: bool = False) -> dict:
    passed = sum(c.passed for c in checks)
    total = 5
    return {
        "gradable": (not failed_early) and all(c.passed for c in checks),
        "score": round(100 * passed / total),
        "checks": [asdict(c) for c in checks],
    }
