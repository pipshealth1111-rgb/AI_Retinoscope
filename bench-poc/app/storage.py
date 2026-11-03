"""Local capture log (SQLite + image files).

Stores NO names, phone numbers or other direct identifiers: only an anonymous
subject code chosen by the study team. Keep the code-to-person key on paper or
in a separate access-controlled file, per the study protocol (DPDP Act 2023).
"""
from __future__ import annotations

import csv
import io
import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .config import DATA_DIR

COLUMNS = [
    ("id", "TEXT PRIMARY KEY"),
    ("created_at", "TEXT"),
    ("operator", "TEXT"),
    ("operator_role", "TEXT"),
    ("site", "TEXT"),
    ("subject_code", "TEXT"),
    ("eye", "TEXT"),
    ("dilated", "TEXT"),
    ("attempt", "INTEGER"),
    ("source", "TEXT"),
    ("image_file", "TEXT"),
    ("width", "INTEGER"),
    ("height", "INTEGER"),
    ("gradable", "INTEGER"),
    ("quality_score", "INTEGER"),
    ("quality_json", "TEXT"),
    ("dr_grade", "INTEGER"),
    ("dr_label", "TEXT"),
    ("referable", "INTEGER"),
    ("certainty", "REAL"),
    ("model_name", "TEXT"),
    ("notes", "TEXT"),
    ("expert_gradable", "INTEGER"),
    ("expert_grade", "INTEGER"),
    ("expert_name", "TEXT"),
    ("reviewed_at", "TEXT"),
]
EXPORT_COLUMNS = [c for c, _ in COLUMNS if c != "quality_json"] + [
    "q_fov", "q_exposure", "q_focus", "q_contrast", "q_uniformity"]


class Store:
    def __init__(self, data_dir: Path = DATA_DIR):
        self.dir = Path(data_dir)
        self.img_dir = self.dir / "captures"
        self.img_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.dir / "captures.sqlite"
        with self._conn() as c:
            c.execute(f"CREATE TABLE IF NOT EXISTS captures ({', '.join(f'{n} {t}' for n, t in COLUMNS)})")

    def _conn(self):
        c = sqlite3.connect(self.db_path)
        c.row_factory = sqlite3.Row
        return c

    def next_attempt(self, subject_code: str, eye: str) -> int:
        with self._conn() as c:
            r = c.execute("SELECT COUNT(*) FROM captures WHERE subject_code=? AND eye=?", (subject_code, eye)).fetchone()
        return int(r[0]) + 1

    def save_image(self, data: bytes, ext: str) -> tuple[str, str]:
        cid = uuid.uuid4().hex[:12]
        day = datetime.now().strftime("%Y%m%d")
        (self.img_dir / day).mkdir(exist_ok=True)
        rel = f"{day}/{cid}{ext}"
        (self.img_dir / rel).write_bytes(data)
        return cid, rel

    def add(self, row: dict) -> dict:
        row = {**row, "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        cols = [c for c, _ in COLUMNS if c in row]
        with self._conn() as c:
            c.execute(f"INSERT INTO captures ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                      [row[k] for k in cols])
        return self.get(row["id"])

    def get(self, cid: str) -> dict | None:
        with self._conn() as c:
            r = c.execute("SELECT * FROM captures WHERE id=?", (cid,)).fetchone()
        return dict(r) if r else None

    def list(self, limit: int = 500) -> list[dict]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM captures ORDER BY rowid DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]

    def review(self, cid: str, expert_gradable: int | None, expert_grade: int | None, expert_name: str) -> dict | None:
        with self._conn() as c:
            c.execute("UPDATE captures SET expert_gradable=?, expert_grade=?, expert_name=?, reviewed_at=? WHERE id=?",
                      (expert_gradable, expert_grade, expert_name,
                       datetime.now(timezone.utc).isoformat(timespec="seconds"), cid))
        return self.get(cid)

    def delete(self, cid: str) -> bool:
        row = self.get(cid)
        if not row:
            return False
        p = self.img_dir / row["image_file"]
        if p.exists():
            p.unlink()
        with self._conn() as c:
            c.execute("DELETE FROM captures WHERE id=?", (cid,))
        return True

    def stats(self) -> dict:
        rows = self.list(100000)
        def summarise(rs):
            n = len(rs)
            g = sum(1 for r in rs if r["gradable"])
            subjects = {(r["subject_code"], r["eye"]) for r in rs}
            eyes_ok = {(r["subject_code"], r["eye"]) for r in rs if r["gradable"]}
            reviewed = [r for r in rs if r["expert_gradable"] is not None]
            agree = sum(1 for r in reviewed if bool(r["gradable"]) == bool(r["expert_gradable"]))
            return {
                "captures": n,
                "gradable": g,
                "gradable_rate": round(100 * g / n, 1) if n else None,
                "eyes": len(subjects),
                "eyes_with_gradable": len(eyes_ok),
                "eye_success_rate": round(100 * len(eyes_ok) / len(subjects), 1) if subjects else None,
                "attempts_per_eye": round(n / len(subjects), 2) if subjects else None,
                "reviewed": len(reviewed),
                "gate_agreement": round(100 * agree / len(reviewed), 1) if reviewed else None,
            }
        by_op: dict[str, list] = {}
        for r in rows:
            by_op.setdefault(f"{r['operator'] or '?'} ({r['operator_role'] or '?'})", []).append(r)
        return {"overall": summarise(rows),
                "by_operator": [{"operator": k, **summarise(v)} for k, v in sorted(by_op.items())]}

    def export_csv(self) -> str:
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=EXPORT_COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in reversed(self.list(100000)):
            q = {c["key"]: c["value"] for c in json.loads(r.get("quality_json") or "{}").get("checks", [])}
            w.writerow({**r, **{f"q_{k}": v for k, v in q.items()}})
        return buf.getvalue()
