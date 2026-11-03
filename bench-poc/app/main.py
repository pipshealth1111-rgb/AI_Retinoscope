"""PIPS Retinoscope bench prototype - local web app.

Run:  uvicorn app.main:app --port 8000   then open http://localhost:8000

RESEARCH PROTOTYPE - NOT FOR DIAGNOSIS. Not developed under IEC 62304.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import grader, quality
from .config import APP_NAME, APP_VERSION, DATA_DIR, DISCLAIMER, ICDR_GRADES, MODELS_DIR, QUALITY, WEB_DIR
from .storage import Store

MAX_BYTES = 40 * 1024 * 1024
ALLOWED = {".jpg": ".jpg", ".jpeg": ".jpg", ".png": ".png", ".tif": ".tif", ".tiff": ".tif", ".bmp": ".bmp"}


class Review(BaseModel):
    expert_gradable: int | None = None
    expert_grade: int | None = None
    expert_name: str = ""


def create_app(data_dir: Path = DATA_DIR, models_dir: Path = MODELS_DIR) -> FastAPI:
    app = FastAPI(title=APP_NAME, version=APP_VERSION)
    store = Store(data_dir)

    @app.get("/api/info")
    def info():
        return {
            "name": APP_NAME, "version": APP_VERSION, "disclaimer": DISCLAIMER,
            "model": grader.model_info(models_dir), "grades": ICDR_GRADES, "quality_thresholds": QUALITY,
        }

    @app.post("/api/analyse")
    async def analyse(
        image: UploadFile = File(...),
        operator: str = Form(""), operator_role: str = Form(""), site: str = Form(""),
        subject_code: str = Form(...), eye: str = Form(...), dilated: str = Form("yes"),
        source: str = Form("import"), notes: str = Form(""),
    ):
        data = await image.read()
        if len(data) > MAX_BYTES:
            raise HTTPException(413, "Image larger than 40 MB")
        ext = ALLOWED.get(Path(image.filename or "x.jpg").suffix.lower(), ".jpg")
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(400, "Could not read that file as an image")
        subject_code = subject_code.strip().upper()
        if not subject_code:
            raise HTTPException(400, "Subject code is required")
        if eye not in ("R", "L"):
            raise HTTPException(400, "Eye must be R or L")

        q = quality.assess(img)
        g = grader.grade(img, models_dir) if q["gradable"] else {
            "available": grader.model_info(models_dir) is not None, "skipped": True,
            "message": "Not graded: image failed the quality check. Retake."}
        cid, rel = store.save_image(data, ext)
        row = store.add({
            "id": cid, "operator": operator.strip(), "operator_role": operator_role, "site": site.strip(),
            "subject_code": subject_code, "eye": eye, "dilated": dilated,
            "attempt": store.next_attempt(subject_code, eye), "source": source, "image_file": rel,
            "width": img.shape[1], "height": img.shape[0],
            "gradable": int(q["gradable"]), "quality_score": q["score"], "quality_json": json.dumps(q),
            "dr_grade": g.get("grade"), "dr_label": g.get("grade_label"),
            "referable": None if g.get("referable") is None else int(g["referable"]),
            "certainty": g.get("certainty"), "model_name": (g.get("model") or {}).get("name"),
            "notes": notes.strip(),
        })
        return {"capture": row, "quality": q, "grading": g, "disclaimer": DISCLAIMER}

    @app.get("/api/captures")
    def captures():
        return store.list()

    @app.get("/api/stats")
    def stats():
        return store.stats()

    @app.get("/api/captures/{cid}/image")
    def capture_image(cid: str):
        row = store.get(cid)
        if not row:
            raise HTTPException(404)
        return FileResponse(store.img_dir / row["image_file"])

    @app.post("/api/captures/{cid}/review")
    def review(cid: str, body: Review):
        if body.expert_grade is not None and not 0 <= body.expert_grade < len(ICDR_GRADES):
            raise HTTPException(400, "Grade out of range")
        row = store.review(cid, body.expert_gradable, body.expert_grade, body.expert_name.strip())
        if not row:
            raise HTTPException(404)
        return row

    @app.delete("/api/captures/{cid}")
    def delete(cid: str):
        if not store.delete(cid):
            raise HTTPException(404)
        return {"deleted": cid}

    @app.get("/api/export.csv", response_class=PlainTextResponse)
    def export():
        return PlainTextResponse(store.export_csv(), media_type="text/csv",
                                 headers={"Content-Disposition": "attachment; filename=retinoscope_captures.csv"})

    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")
    return app


app = create_app()
