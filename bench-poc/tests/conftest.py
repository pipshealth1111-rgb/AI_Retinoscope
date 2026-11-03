import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tools.make_test_images import good, variants  # noqa: E402


@pytest.fixture(scope="session")
def images():
    return variants(good(size=(1200, 1600)))


@pytest.fixture(scope="session")
def jpeg(images):
    def enc(name):
        ok, buf = cv2.imencode(".jpg", images[name])
        return buf.tobytes()
    return enc


def make_dummy_model(dest: Path, output: str = "regression", value: float = 2.2):
    """Tiny ONNX net that ignores the image and returns a fixed score. Tests the plumbing only."""
    import onnx
    from onnx import TensorProto, helper

    n = 1 if output == "regression" else 5
    vals = [value] if n == 1 else [0.1, 0.2, 3.0, 0.1, 0.0]
    nodes = [
        helper.make_node("ReduceMean", ["image"], ["m"], axes=[1, 2, 3], keepdims=0),
        helper.make_node("Mul", ["m", "zero"], ["z"]),
        helper.make_node("Add", ["z", "bias"], ["score"]),
    ]
    g = helper.make_graph(
        nodes, "dummy",
        [helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 3, 64, 64])],
        [helper.make_tensor_value_info("score", TensorProto.FLOAT, [1, n])],
        [helper.make_tensor("zero", TensorProto.FLOAT, [1, 1], [0.0]),
         helper.make_tensor("bias", TensorProto.FLOAT, [1, n], vals)],
    )
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    dest.mkdir(parents=True, exist_ok=True)
    onnx.save(m, dest / "dr_model.onnx")
    (dest / "dr_model.json").write_text(json.dumps({
        "name": "dummy-test-model", "version": "test", "licence": "n/a", "source": "tests",
        "output": output, "input_size": 64}))
