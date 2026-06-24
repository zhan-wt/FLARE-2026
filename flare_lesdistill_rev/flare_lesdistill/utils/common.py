"""Common utilities: reproducibility, config I/O, and efficiency logging.

The efficiency logger is deliberately *FLARE-style*: it records end-to-end
wall-clock latency broken down into preprocessing, model forward, and
postprocessing, plus peak GPU memory. The FLARE challenges score running time
and resource consumption alongside accuracy, so every inference path in this
repository is wrapped by :class:`EfficiencyLogger`.
"""
from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import random
import time
from typing import Any, Dict, Iterator, Optional

import numpy as np

try:
    import torch

    _HAS_TORCH = True
except Exception:  # pragma: no cover - torch optional for some utilities
    _HAS_TORCH = False


# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
def seed_everything(seed: int = 1234, deterministic: bool = True) -> None:
    """Seed Python, NumPy and (if available) PyTorch RNGs.

    Parameters
    ----------
    seed:
        Integer seed.
    deterministic:
        If True, request deterministic cuDNN kernels. This can slow training but
        makes ablations reproducible -- important because FLARE hidden test sets
        punish over-tuning and we want runs to be comparable.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if _HAS_TORCH:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False


def get_device(prefer_cuda: bool = True) -> "torch.device":
    """Return a CUDA device when available, else CPU."""
    if _HAS_TORCH and prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
def load_config(path: str) -> Dict[str, Any]:
    """Load a YAML/JSON config file into a plain dict.

    YAML is preferred for human editing but we fall back to JSON if PyYAML is
    not installed so the repo runs in minimal environments.
    """
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    if path.endswith((".yaml", ".yml")):
        try:
            import yaml  # type: ignore

            return yaml.safe_load(text)
        except Exception:
            # Extremely small YAML subset fallback (flat key: value) is risky;
            # we instead require PyYAML for YAML files and raise a clear error.
            raise RuntimeError(
                "PyYAML is required to read YAML configs. "
                "Install pyyaml or pass a .json config."
            )
    return json.loads(text)


def save_json(obj: Any, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_json_default)


def _json_default(o: Any) -> Any:
    if dataclasses.is_dataclass(o):
        return dataclasses.asdict(o)
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


# --------------------------------------------------------------------------- #
# Efficiency logging (FLARE-style)
# --------------------------------------------------------------------------- #
@dataclasses.dataclass
class EfficiencyRecord:
    """One per-case efficiency record, mirroring FLARE resource scoring."""

    case_id: str
    preprocess_s: float = 0.0
    forward_s: float = 0.0
    postprocess_s: float = 0.0
    total_s: float = 0.0
    peak_gpu_mem_mb: float = 0.0

    def finalize(self) -> "EfficiencyRecord":
        self.total_s = self.preprocess_s + self.forward_s + self.postprocess_s
        return self


class EfficiencyLogger:
    """Accumulates :class:`EfficiencyRecord` objects and reports aggregates.

    Usage
    -----
    >>> logger = EfficiencyLogger()
    >>> with logger.case("case_0001") as rec:
    ...     with logger.stage(rec, "preprocess"):
    ...         ...  # NIfTI I/O, resample, HU clip, crop
    ...     with logger.stage(rec, "forward"):
    ...         ...  # model(s)
    ...     with logger.stage(rec, "postprocess"):
    ...         ...  # argmax, lesion-preserving cleanup, resample back
    >>> logger.summary()
    """

    def __init__(self) -> None:
        self.records: list[EfficiencyRecord] = []

    @contextlib.contextmanager
    def case(self, case_id: str) -> Iterator[EfficiencyRecord]:
        if _HAS_TORCH and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        rec = EfficiencyRecord(case_id=case_id)
        try:
            yield rec
        finally:
            if _HAS_TORCH and torch.cuda.is_available():
                rec.peak_gpu_mem_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
            rec.finalize()
            self.records.append(rec)

    @contextlib.contextmanager
    def stage(self, rec: EfficiencyRecord, name: str) -> Iterator[None]:
        if _HAS_TORCH and torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        try:
            yield
        finally:
            if _HAS_TORCH and torch.cuda.is_available():
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            setattr(rec, f"{name}_s", getattr(rec, f"{name}_s") + dt)

    def summary(self) -> Dict[str, float]:
        if not self.records:
            return {}
        arr = lambda k: np.array([getattr(r, k) for r in self.records], dtype=np.float64)
        out = {
            "n_cases": float(len(self.records)),
            "total_s_mean": float(arr("total_s").mean()),
            "total_s_std": float(arr("total_s").std()),
            "preprocess_s_mean": float(arr("preprocess_s").mean()),
            "forward_s_mean": float(arr("forward_s").mean()),
            "postprocess_s_mean": float(arr("postprocess_s").mean()),
            "peak_gpu_mem_mb_max": float(arr("peak_gpu_mem_mb").max()),
        }
        return out


@contextlib.contextmanager
def timer(name: str = "block") -> Iterator[Dict[str, float]]:
    """Lightweight standalone timer returning elapsed seconds in a dict."""
    holder: Dict[str, float] = {}
    t0 = time.perf_counter()
    try:
        yield holder
    finally:
        holder["elapsed_s"] = time.perf_counter() - t0
