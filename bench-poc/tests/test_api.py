from fastapi.testclient import TestClient

from app.main import create_app
from conftest import make_dummy_model

FORM = {"operator": "Dr Test", "operator_role": "GP", "subject_code": "s-001", "eye": "R", "dilated": "yes"}


def client(tmp_path, with_model=True, output="regression"):
    models = tmp_path / "models"
    if with_model:
        make_dummy_model(models, output)
    else:
        models.mkdir()
    return TestClient(create_app(data_dir=tmp_path / "data", models_dir=models))


def post(c, jpeg, name, **extra):
    return c.post("/api/analyse", data={**FORM, **extra}, files={"image": (f"{name}.jpg", jpeg(name), "image/jpeg")})


def test_good_image_is_graded(tmp_path, jpeg):
    c = client(tmp_path)
    r = post(c, jpeg, "good").json()
    assert r["quality"]["gradable"]
    g = r["grading"]
    assert g["available"] and g["grade"] == 2 and g["referable"] is True
    assert r["capture"]["subject_code"] == "S-001" and r["capture"]["attempt"] == 1
    assert "Not for diagnosis" in r["disclaimer"]


def test_softmax_model(tmp_path, jpeg):
    g = post(client(tmp_path, output="softmax"), jpeg, "good").json()["grading"]
    assert g["grade"] == 2 and len(g["probabilities"]) == 5


def test_ungradable_image_is_not_graded(tmp_path, jpeg):
    r = post(client(tmp_path), jpeg, "blurred").json()
    assert not r["quality"]["gradable"]
    assert r["grading"].get("skipped") and "grade" not in r["grading"]


def test_no_model_never_invents_a_grade(tmp_path, jpeg):
    r = post(client(tmp_path, with_model=False), jpeg, "good").json()
    assert r["grading"]["available"] is False and "grade" not in r["grading"]


def test_stats_review_export_delete(tmp_path, jpeg):
    c = client(tmp_path)
    a = post(c, jpeg, "blurred").json()["capture"]
    b = post(c, jpeg, "good").json()["capture"]
    assert b["attempt"] == 2
    s = c.get("/api/stats").json()["overall"]
    assert s["captures"] == 2 and s["gradable_rate"] == 50.0 and s["eye_success_rate"] == 100.0
    c.post(f"/api/captures/{a['id']}/review", json={"expert_gradable": 0, "expert_name": "Dr Eye"})
    c.post(f"/api/captures/{b['id']}/review", json={"expert_gradable": 1, "expert_grade": 2, "expert_name": "Dr Eye"})
    assert c.get("/api/stats").json()["overall"]["gate_agreement"] == 100.0
    csv = c.get("/api/export.csv").text
    assert "q_focus" in csv.splitlines()[0] and len(csv.strip().splitlines()) == 3
    assert c.get(f"/api/captures/{a['id']}/image").status_code == 200
    assert c.delete(f"/api/captures/{a['id']}").status_code == 200
    assert len(c.get("/api/captures").json()) == 1


def test_rejects_bad_input(tmp_path, jpeg):
    c = client(tmp_path)
    assert post(c, jpeg, "good", eye="X").status_code == 400
    r = c.post("/api/analyse", data=FORM, files={"image": ("x.jpg", b"not an image", "image/jpeg")})
    assert r.status_code == 400
