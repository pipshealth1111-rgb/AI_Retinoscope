"""Generate synthetic fundus-like images to exercise the quality gate.

These are NOT real retinas and must never be used to judge the DR model.
They only test that each quality check fires for the right reason.

    python -m tools.make_test_images tests/fixtures
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np


def _vessel_tree(img, start, angle, length, width, depth, rng):
    if depth == 0 or length < 8:
        return
    x, y = start
    pts = []
    a = angle
    for _ in range(int(length / 6)):
        a += rng.normal(0, 0.08)
        x += 6 * np.cos(a)
        y += 6 * np.sin(a)
        pts.append((int(x), int(y)))
    if len(pts) > 1:
        cv2.polylines(img, [np.array(pts, np.int32)], False, (20, 25, 120), max(1, int(width)), cv2.LINE_AA)
    end = pts[-1] if pts else start
    for da in (-0.5, 0.45):
        _vessel_tree(img, end, a + da + rng.normal(0, 0.1), length * 0.72, width * 0.72, depth - 1, rng)


def good(size=(2448, 3264), seed=0, lesions=True) -> np.ndarray:
    rng = np.random.default_rng(seed)
    h, w = size
    img = np.zeros((h, w, 3), np.uint8)
    cy, cx, r = h // 2, w // 2, int(h * 0.46)
    yy, xx = np.mgrid[0:h, 0:w]
    d = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2) / r
    inside = d <= 1
    shade = np.clip(1.0 - 0.35 * d ** 2, 0, 1)
    img[..., 2] = np.where(inside, 205 * shade, 0)  # R
    img[..., 1] = np.where(inside, 95 * shade, 0)   # G
    img[..., 0] = np.where(inside, 45 * shade, 0)   # B
    # texture
    noise = rng.normal(0, 6, (h // 8, w // 8))
    noise = cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)
    img = np.clip(img.astype(np.float32) + (noise[..., None] * inside[..., None]), 0, 255).astype(np.uint8)
    # macula
    mx, my = cx + int(0.1 * r), cy
    cv2.circle(img, (mx, my), int(0.12 * r), (30, 60, 150), -1, cv2.LINE_AA)
    img = cv2.GaussianBlur(img, (0, 0), 6)
    # optic disc and vessels
    ox, oy = cx - int(0.45 * r), cy
    for k, ang in enumerate((-1.2, -0.6, 0.6, 1.2, 0.0)):
        _vessel_tree(img, (ox, oy), ang, 0.55 * r, 12, 5, rng)
    cv2.circle(img, (ox, oy), int(0.11 * r), (150, 215, 245), -1, cv2.LINE_AA)
    if lesions:
        for _ in range(12):
            px, py = int(cx + rng.uniform(-0.5, 0.5) * r), int(cy + rng.uniform(-0.5, 0.5) * r)
            cv2.circle(img, (px, py), int(rng.uniform(4, 9)), (10, 10, 110), -1, cv2.LINE_AA)
    img = cv2.GaussianBlur(img, (0, 0), 1.2)
    img[~inside] = 0
    return img


def variants(base: np.ndarray) -> dict[str, np.ndarray]:
    h, w = base.shape[:2]
    out = {"good": base}
    out["blurred"] = cv2.GaussianBlur(base, (0, 0), 14)
    out["dark"] = (base.astype(np.float32) * 0.15).astype(np.uint8)
    out["overexposed"] = np.clip(base.astype(np.float32) * 2.6 + 40 * (base.max(axis=2, keepdims=True) > 0), 0, 255).astype(np.uint8)
    m = np.float32([[1, 0, w * 0.42], [0, 1, h * 0.35]])
    out["off_centre"] = cv2.warpAffine(base, m, (w, h))
    out["no_retina"] = np.zeros_like(base)
    r = 0.46 * h  # retina radius used in good()
    x = np.arange(w, dtype=np.float32)
    ramp = np.clip((x - (w / 2 - r)) / (2 * r), 0, 1) * 0.95 + 0.05
    ramp = np.tile(ramp, (h, 1))[..., None]
    out["uneven"] = (base.astype(np.float32) * ramp).astype(np.uint8)
    return out


def main(dest: str = "tests/fixtures") -> None:
    p = Path(dest)
    p.mkdir(parents=True, exist_ok=True)
    for name, img in variants(good()).items():
        cv2.imwrite(str(p / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        print("wrote", p / f"{name}.jpg")


if __name__ == "__main__":
    main(*sys.argv[1:])
