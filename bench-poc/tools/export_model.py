"""Download an open-source DR model from Hugging Face and convert it to ONNX.

Run ONCE on a machine with internet:

    pip install -r requirements-export.txt
    python -m tools.export_model                       # default: ClementP/FundusDRGrading-resnet18 (MIT)

Writes models/dr_model.onnx and models/dr_model.json. After that the bench app
runs fully offline with onnxruntime only (no PyTorch).

Licence notes (checked 3 Nov 2026, re-check before any external use):
- ClementP/FundusDRGrading-* weights: MIT. Trained on APTOS, EyePACS, IDRiD, DDR.
  Some of those datasets restrict use to research. OK for a research bench demo
  and grant application; NOT a basis for the commercial product.
- bitfount/RETFound_DR_IDRID: CC BY-NC 4.0 (non-commercial), greyscale input.
Always check the model card for the exact input size and normalisation, and
confirm with tools/evaluate.py on a labelled public set (e.g. IDRiD, CC BY 4.0)
before showing any numbers.
"""
from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

PRESETS = {
    "ClementP/FundusDRGrading-resnet18": {
        "licence": "MIT (weights); training data partly research-only",
        "output": "regression", "input_size": 512, "greyscale": False,
        "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225],
    },
    "bitfount/RETFound_DR_IDRID": {
        "licence": "CC BY-NC 4.0 (non-commercial)",
        "output": "softmax", "input_size": 224, "greyscale": True,
        "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225],
    },
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="ClementP/FundusDRGrading-resnet18")
    ap.add_argument("--size", type=int, help="input size override")
    ap.add_argument("--output", choices=["regression", "softmax"], help="output type override")
    ap.add_argument("--dest", default="models")
    a = ap.parse_args()

    import timm
    import torch

    preset = dict(PRESETS.get(a.repo, {"licence": "CHECK MODEL CARD", "output": "softmax", "input_size": 512,
                                       "greyscale": False, "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}))
    if a.size:
        preset["input_size"] = a.size
    if a.output:
        preset["output"] = a.output

    print(f"Downloading {a.repo} ...")
    model = timm.create_model(f"hf-hub:{a.repo}", pretrained=True).eval()
    n_out = model.get_classifier().out_features if hasattr(model.get_classifier(), "out_features") else None
    if n_out == 1:
        preset["output"] = "regression"
    elif n_out:
        preset["output"] = "softmax"

    dest = Path(a.dest)
    dest.mkdir(parents=True, exist_ok=True)
    s = preset["input_size"]
    x = torch.zeros(1, 3, s, s)
    torch.onnx.export(model, x, dest / "dr_model.onnx", input_names=["image"], output_names=["score"],
                      opset_version=17, dynamic_axes={"image": {0: "n"}, "score": {0: "n"}})
    card = {
        "name": a.repo.split("/")[-1], "version": date.today().isoformat(), "source": f"https://huggingface.co/{a.repo}",
        "outputs": n_out, **preset,
        "note": "Research use only. Third-party model, not validated by PIPS Health. Not for diagnosis.",
    }
    (dest / "dr_model.json").write_text(json.dumps(card, indent=2))
    print(f"Wrote {dest / 'dr_model.onnx'} and dr_model.json ({preset['output']}, {s}px).")


if __name__ == "__main__":
    main()
