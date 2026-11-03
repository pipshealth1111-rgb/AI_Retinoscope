"""Check the installed DR model against a labelled image set.

    python -m tools.evaluate path/to/images labels.csv

labels.csv needs two columns: image (file name) and grade (0-4, ICDR).
For example the IDRiD "B. Disease Grading" test set (103 images, CC BY 4.0).

Prints referable-DR sensitivity / specificity (grade >= 2), exact-grade
accuracy and quadratic weighted kappa. Images that fail the quality gate are
counted separately (as "ungradable"), the same way the app treats them.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import cv2
import numpy as np

from app import grader, quality
from app.config import REFERABLE_FROM_GRADE


def qwk(a: list[int], b: list[int], k: int = 5) -> float:
    o = np.zeros((k, k))
    for x, y in zip(a, b):
        o[x, y] += 1
    w = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)]) / (k - 1) ** 2
    e = np.outer(o.sum(1), o.sum(0)) / max(o.sum(), 1)
    return float(1 - (w * o).sum() / max((w * e).sum(), 1e-9))


def main(img_dir: str, labels: str) -> None:
    rows = list(csv.DictReader(open(labels)))
    truth, pred, ungradable = [], [], 0
    for r in rows:
        name = r.get("image") or r.get("Image name") or r.get("id_code")
        g = int(r.get("grade") or r.get("Retinopathy grade") or r.get("diagnosis"))
        p = next((q for q in Path(img_dir).glob(f"{name}*")), None)
        if p is None:
            continue
        img = cv2.imread(str(p))
        if not quality.assess(img)["gradable"]:
            ungradable += 1
            continue
        res = grader.grade(img)
        if not res["available"]:
            sys.exit("No model installed")
        truth.append(g)
        pred.append(res["grade"])
    t, pr = np.array(truth), np.array(pred)
    ref_t, ref_p = t >= REFERABLE_FROM_GRADE, pr >= REFERABLE_FROM_GRADE
    sens = (ref_t & ref_p).sum() / max(ref_t.sum(), 1)
    spec = (~ref_t & ~ref_p).sum() / max((~ref_t).sum(), 1)
    print(f"graded {len(t)}, ungradable by gate {ungradable}")
    print(f"referable DR  sensitivity {sens:.1%}  specificity {spec:.1%}")
    print(f"exact grade accuracy {np.mean(t == pr):.1%}   quadratic kappa {qwk(list(t), list(pr)):.3f}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
