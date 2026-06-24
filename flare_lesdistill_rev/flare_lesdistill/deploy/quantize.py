"""Deployment acceleration: AMP, ONNX export, and INT8 PTQ scaffolding.

The FLARE "Fast / Low-resource" axes require a real engineering loop, not just a
fast forward pass. This module provides:

* :func:`benchmark_latency` -- end-to-end latency/throughput with optional AMP.
* :func:`export_onnx` -- export the fast student to ONNX (opset 17) with dynamic
  spatial axes.
* :class:`Int8Calibrator` -- a TensorRT INT8 entropy-calibrator *scaffold* that
  feeds an unlabeled calibration set (no labels, no retraining), mirroring the
  MedPTQ recipe (Qu et al., arXiv:2501.17343).

Honesty note
------------
Actually building a TensorRT engine requires the ``tensorrt`` and ``pycuda``
packages and a CUDA GPU, which are not assumed in this repo's test environment.
The calibrator class is therefore import-guarded and self-documents the exact
steps; ``export_onnx`` and ``benchmark_latency`` run anywhere PyTorch runs. The
expected INT8 gains to verify (from MedPTQ): ~3.2-3.8x smaller, ~2-2.7x faster,
1.1-1.5x less GPU memory, |delta mDSC| <= 0.006 -- AND a *separate* small-lesion
recall check before/after quantization, which the aggregate mDSC can hide.
"""
from __future__ import annotations

import os
import time
from typing import Dict, Iterable, Optional, Sequence

import numpy as np

try:
    import torch
    _HAS_TORCH = True
except Exception:  # pragma: no cover
    _HAS_TORCH = False


def benchmark_latency(
    model,
    input_shape: Sequence[int] = (1, 1, 64, 96, 96),
    n_warmup: int = 3,
    n_iter: int = 10,
    amp: bool = False,
    device: Optional["torch.device"] = None,
) -> Dict[str, float]:
    """Measure forward latency (ms) and throughput (volumes/s)."""
    if not _HAS_TORCH:
        raise RuntimeError("PyTorch required for benchmarking.")
    if device is None:
        device = next(model.parameters()).device
    model.eval()
    x = torch.randn(*input_shape, device=device)
    use_amp = amp and (device.type == "cuda")

    with torch.no_grad():
        for _ in range(n_warmup):
            _forward(model, x, use_amp)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_iter):
            _forward(model, x, use_amp)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / n_iter

    return dict(latency_ms=dt * 1000.0, throughput_vps=1.0 / dt,
                amp=float(use_amp), device=0.0 if device.type == "cpu" else 1.0)


def _forward(model, x, use_amp):
    if use_amp:
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            out = model(x)
    else:
        out = model(x)
    return out[0] if isinstance(out, (list, tuple)) else out


def count_parameters_mb(model, dtype_bytes: int = 4) -> float:
    """Approximate model size in MB at a given parameter dtype."""
    n = sum(p.numel() for p in model.parameters())
    return n * dtype_bytes / (1024 ** 2)


def export_onnx(
    model,
    out_path: str,
    input_shape: Sequence[int] = (1, 1, 64, 96, 96),
    opset: int = 17,
    dynamic_spatial: bool = True,
) -> str:
    """Export ``model`` to ONNX. Returns the output path.

    Spatial axes (D, H, W) are marked dynamic so the engine can accept the
    variable patch sizes used by sliding-window inference.
    """
    if not _HAS_TORCH:
        raise RuntimeError("PyTorch required for ONNX export.")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    model.eval()
    device = next(model.parameters()).device
    dummy = torch.randn(*input_shape, device=device)

    dynamic_axes = None
    if dynamic_spatial:
        dynamic_axes = {
            "input": {0: "batch", 2: "D", 3: "H", 4: "W"},
            "output": {0: "batch", 2: "D", 3: "H", 4: "W"},
        }
    # wrap to force a single tensor output (drop deep supervision list)
    wrapper = _SingleOutputWrapper(model)
    # Constant folding refuses to fold tensors that require grad (true after
    # training). Temporarily disable requires_grad on all parameters, then restore.
    saved = [(p, p.requires_grad) for p in model.parameters()]
    for p, _ in saved:
        p.requires_grad_(False)
    try:
        with torch.no_grad():
            torch.onnx.export(
                wrapper, dummy, out_path,
                input_names=["input"], output_names=["output"],
                opset_version=opset, dynamic_axes=dynamic_axes,
                do_constant_folding=True,
            )
    finally:
        for p, rg in saved:
            p.requires_grad_(rg)
    return out_path


class _SingleOutputWrapper:
    """Callable wrapper returning only the main logits (for clean ONNX graphs)."""

    def __init__(self, model):
        self.model = model

    def __call__(self, x):
        out = self.model(x)
        return out[0] if isinstance(out, (list, tuple)) else out

    def eval(self):
        self.model.eval()
        return self

    def parameters(self):
        return self.model.parameters()

    # torch.onnx.export calls .train(False) etc.
    def train(self, mode=True):
        self.model.train(mode)
        return self

    def __getattr__(self, item):
        return getattr(self.model, item)


# --------------------------------------------------------------------------- #
# INT8 calibration scaffold (TensorRT)
# --------------------------------------------------------------------------- #
class Int8Calibrator:
    """Entropy-calibrator scaffold feeding an *unlabeled* calibration set.

    This mirrors the MedPTQ post-training-quantization recipe: collect a few
    hundred unlabeled patches, compute activation histograms, and let TensorRT
    derive INT8 scales -- no labels, no fine-tuning. The actual TensorRT binding
    is intentionally left as documented hooks because it requires the ``tensorrt``
    package + CUDA, which this repository does not assume.

    To complete on a TensorRT-enabled machine:
      1. ``pip install tensorrt pycuda``.
      2. Subclass ``trt.IInt8EntropyCalibrator2`` and forward ``get_batch`` to
         :meth:`next_batch` below.
      3. Build the engine from the ONNX file with INT8 enabled and this calibrator.
      4. Re-run evaluation AND :func:`small lesion recall` before/after.
    """

    def __init__(self, calib_loader: Iterable, max_batches: int = 200,
                 cache_file: str = "int8_calib.cache"):
        self.loader = iter(calib_loader)
        self.max_batches = max_batches
        self.cache_file = cache_file
        self._count = 0

    def next_batch(self) -> Optional[np.ndarray]:
        """Return the next calibration batch as a contiguous float32 array."""
        if self._count >= self.max_batches:
            return None
        try:
            batch = next(self.loader)
        except StopIteration:
            return None
        self._count += 1
        img = batch["image"] if isinstance(batch, dict) else batch
        if _HAS_TORCH and hasattr(img, "numpy"):
            img = img.detach().cpu().numpy()
        return np.ascontiguousarray(img, dtype=np.float32)

    def read_cache(self) -> Optional[bytes]:
        if os.path.exists(self.cache_file):
            with open(self.cache_file, "rb") as f:
                return f.read()
        return None

    def write_cache(self, cache: bytes) -> None:
        with open(self.cache_file, "wb") as f:
            f.write(cache)


def deployment_report(fp32_model, student_model,
                      input_shape=(1, 1, 64, 96, 96),
                      device=None) -> Dict[str, Dict[str, float]]:
    """Produce an FP32 vs (simulated) compressed comparison table.

    Real INT8 numbers require TensorRT; here we report measured FP32/AMP latency
    and *parameter-size* estimates at FP32/FP16/INT8 byte widths so the report
    structure matches the paper's deployment table. The INT8 *accuracy* row is
    left as TBD pending a TensorRT build on real data.
    """
    rep: Dict[str, Dict[str, float]] = {}
    rep["fp32"] = {
        **benchmark_latency(fp32_model, input_shape, amp=False, device=device),
        "size_mb": count_parameters_mb(fp32_model, 4),
    }
    rep["student_fp32"] = {
        **benchmark_latency(student_model, input_shape, amp=False, device=device),
        "size_mb": count_parameters_mb(student_model, 4),
    }
    rep["student_fp16_est"] = {
        "size_mb": count_parameters_mb(student_model, 2),
        "note_amp_latency": benchmark_latency(student_model, input_shape, amp=True, device=device)["latency_ms"]
        if (device is not None and getattr(device, "type", "cpu") == "cuda") else float("nan"),
    }
    rep["student_int8_est"] = {
        "size_mb": count_parameters_mb(student_model, 1),
        "accuracy_delta_mDSC": float("nan"),  # TBD: requires TensorRT + real data
        "small_lesion_recall_delta": float("nan"),  # TBD: must be measured separately
    }
    return rep
