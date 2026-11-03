import pytest

from app.quality import assess


def failed(r):
    return {c["key"] for c in r["checks"] if not c["passed"]}


def test_good_image_is_gradable(images):
    r = assess(images["good"])
    assert r["gradable"] and r["score"] == 100


@pytest.mark.parametrize("name,expected", [
    ("blurred", "focus"),
    ("dark", "exposure"),
    ("overexposed", "exposure"),
    ("off_centre", "fov"),
    ("no_retina", "fov"),
    ("uneven", "uniformity"),
])
def test_bad_images_fail_for_the_right_reason(images, name, expected):
    r = assess(images[name])
    assert not r["gradable"]
    assert expected in failed(r)


def test_every_failed_check_has_an_operator_hint(images):
    for img in images.values():
        for c in assess(img)["checks"]:
            assert c["hint"]
