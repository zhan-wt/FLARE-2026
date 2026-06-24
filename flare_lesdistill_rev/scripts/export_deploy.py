"""Export the fast student to ONNX and produce a deployment report.

Reports FP32/AMP latency, parameter-size estimates at FP32/FP16/INT8, and writes
an ONNX file. Real INT8 accuracy requires a TensorRT build on real data and is
left as TBD (see flare_lesdistill/deploy/quantize.py for the calibrator scaffold).

Example
-------
    python scripts/export_deploy.py --config configs/default.yaml \
        --student runs/student/student.pt --out runs/deploy
"""
import argparse
import os

import torch

from _common import add_common_args, build_splits, class_layout, setup
from flare_lesdistill.models import build_model
from flare_lesdistill.deploy import benchmark_latency, count_parameters_mb, deployment_report, export_onnx
from flare_lesdistill.utils import save_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_common_args(p)
    p.add_argument("--student", type=str, required=True)
    p.add_argument("--teacher", type=str, default=None, help="optional teacher for size comparison")
    p.add_argument("--teacher-model", type=str, default="resenc")
    p.add_argument("--teacher-preset", type=str, default="M")
    args = p.parse_args()

    ctx = setup(args)
    cfg, device = ctx["cfg"], ctx["device"]
    (splits, pc) = build_splits(cfg)
    num_classes, organ_labels, lesion_label = class_layout(pc)

    student = build_model("student", num_classes, width=cfg.get("student", {}).get("width", 16)).to(device)
    state = torch.load(args.student, map_location=device)
    student.load_state_dict(state["model"] if "model" in state else state)
    student.eval()

    shape = (1, 1, *cfg.get("data", {}).get("shape", [64, 96, 96]))
    os.makedirs(args.out, exist_ok=True)

    # ONNX
    onnx_path = os.path.join(args.out, "student.onnx")
    try:
        export_onnx(student, onnx_path, input_shape=shape)
        onnx_note = f"{os.path.getsize(onnx_path)} bytes"
    except Exception as e:
        onnx_note = f"export failed: {type(e).__name__}: {e}"
    print(f"ONNX: {onnx_note}")

    # deployment report
    teacher = student
    if args.teacher:
        teacher = build_model(args.teacher_model, num_classes, preset=args.teacher_preset).to(device)
        st = torch.load(args.teacher, map_location=device)
        teacher.load_state_dict(st["model"] if "model" in st else st)
        teacher.eval()

    rep = deployment_report(teacher, student, input_shape=shape, device=device)
    rep["onnx"] = onnx_note
    rep["note"] = ("INT8 accuracy + small-lesion-recall deltas are TBD: they "
                   "require a TensorRT build on real data (see deploy/quantize.py).")
    save_json(rep, os.path.join(args.out, "deploy_report.json"))
    print(f"Student size FP32={count_parameters_mb(student,4):.2f}MB "
          f"FP16={count_parameters_mb(student,2):.2f}MB INT8={count_parameters_mb(student,1):.2f}MB")
    print(f"Saved deployment report to {args.out}/deploy_report.json")


if __name__ == "__main__":
    main()
