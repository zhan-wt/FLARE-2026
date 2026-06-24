"""Synthetic abdominal-CT phantom dataset and a real-data adapter stub.

Why synthetic data?
-------------------
The official MICCAI FLARE 2026 datasets and evaluation scripts were not available
to the authors at the time of writing. To keep the *entire* pipeline runnable and
testable (CI, laptop, no downloads), we generate procedural 3D phantoms that mimic
the salient statistics the method depends on:

* a body region (soft tissue) on an air background, with realistic-ish HU values;
* several blob-shaped "organs" with distinct mean intensities;
* small high-/low-contrast "lesions" placed *inside* organs, with controllable
  size distribution (so we can study small-lesion recall);
* anisotropic spacing and intensity noise to exercise robustness code paths.

The phantoms are intentionally simple. They are NOT a model of real anatomy and
the resulting metrics are placeholders for pipeline verification only.

Label convention
----------------
``0`` = background, ``1..K`` = organs, ``K+1`` = lesion (single merged lesion class,
matching the FLARE "all lesions / pan-cancer" setting). This is configurable.
"""
from __future__ import annotations

import dataclasses
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import torch
    from torch.utils.data import Dataset

    _HAS_TORCH = True
except Exception:  # pragma: no cover
    _HAS_TORCH = False

    class Dataset:  # type: ignore
        """Minimal shim so the module imports without torch."""


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclasses.dataclass
class PhantomConfig:
    """Controls the synthetic phantom generator."""

    shape: Tuple[int, int, int] = (64, 96, 96)   # (D, H, W) -- small for speed
    spacing: Tuple[float, float, float] = (2.5, 1.5, 1.5)  # anisotropic, mm
    num_organs: int = 4
    lesion_class_id: Optional[int] = None        # default -> num_organs + 1
    p_has_lesion: float = 0.8                     # fraction of cases with lesions
    n_lesions_range: Tuple[int, int] = (1, 4)
    lesion_radius_vox_range: Tuple[int, int] = (1, 6)  # includes tiny lesions
    organ_hu_means: Tuple[float, ...] = (40.0, 60.0, 30.0, 50.0)
    body_hu_mean: float = 20.0
    air_hu: float = -1000.0
    lesion_hu_delta: float = 45.0                 # lesion contrast vs host organ
    noise_std_hu: float = 15.0
    hu_clip: Tuple[float, float] = (-200.0, 300.0)

    def resolved_lesion_id(self) -> int:
        return self.lesion_class_id if self.lesion_class_id is not None else self.num_organs + 1

    @property
    def num_classes(self) -> int:
        """background + organs + lesion."""
        return self.num_organs + 2


# --------------------------------------------------------------------------- #
# Core procedural generator (pure numpy, torch-free so tests can use it)
# --------------------------------------------------------------------------- #
def _ellipsoid_mask(shape, center, radii) -> np.ndarray:
    zz, yy, xx = np.ogrid[: shape[0], : shape[1], : shape[2]]
    cz, cy, cx = center
    rz, ry, rx = (max(r, 1e-3) for r in radii)
    d = ((zz - cz) / rz) ** 2 + ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2
    return d <= 1.0


def generate_phantom(
    cfg: PhantomConfig, rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(image, label)`` numpy arrays of shape ``cfg.shape``.

    ``image`` is float32 HU-like; ``label`` is int64 with the convention above.
    """
    D, H, W = cfg.shape
    lesion_id = cfg.resolved_lesion_id()

    # 1) background = air
    image = np.full(cfg.shape, cfg.air_hu, dtype=np.float32)
    label = np.zeros(cfg.shape, dtype=np.int64)

    # 2) body: a large ellipsoid of soft tissue
    body_center = (D / 2, H / 2, W / 2)
    body_radii = (D * 0.42, H * 0.40, W * 0.40)
    body = _ellipsoid_mask(cfg.shape, body_center, body_radii)
    image[body] = cfg.body_hu_mean

    # 3) organs: blobs inside the body, each with its own mean HU
    organ_voxels: List[np.ndarray] = []
    for k in range(cfg.num_organs):
        # place organ center somewhere inside the body
        angle = 2 * np.pi * k / cfg.num_organs
        oz = D / 2 + rng.uniform(-0.12, 0.12) * D
        oy = H / 2 + 0.20 * H * np.cos(angle) + rng.uniform(-0.05, 0.05) * H
        ox = W / 2 + 0.20 * W * np.sin(angle) + rng.uniform(-0.05, 0.05) * W
        rr = (
            rng.uniform(0.10, 0.16) * D,
            rng.uniform(0.10, 0.16) * H,
            rng.uniform(0.10, 0.16) * W,
        )
        mask = _ellipsoid_mask(cfg.shape, (oz, oy, ox), rr) & body
        hu = cfg.organ_hu_means[k % len(cfg.organ_hu_means)]
        image[mask] = hu
        label[mask] = k + 1  # organ ids start at 1
        organ_voxels.append(mask)

    # 4) lesions: small high/low contrast blobs inside random organs
    if rng.random() < cfg.p_has_lesion:
        n_les = rng.integers(cfg.n_lesions_range[0], cfg.n_lesions_range[1] + 1)
        for _ in range(int(n_les)):
            host = rng.integers(0, cfg.num_organs)
            idx = np.argwhere(organ_voxels[host])
            if idx.shape[0] == 0:
                continue
            c = idx[rng.integers(0, idx.shape[0])]
            r = rng.integers(
                cfg.lesion_radius_vox_range[0], cfg.lesion_radius_vox_range[1] + 1
            )
            lz = ly = lx = int(r)
            les = _ellipsoid_mask(cfg.shape, tuple(c), (lz, ly, lx)) & organ_voxels[host]
            sign = 1.0 if rng.random() < 0.5 else -1.0
            host_hu = cfg.organ_hu_means[host % len(cfg.organ_hu_means)]
            image[les] = host_hu + sign * cfg.lesion_hu_delta
            label[les] = lesion_id

    # 5) noise + clip (emulates reconstruction noise; exercises robustness)
    image = image + rng.normal(0.0, cfg.noise_std_hu, size=cfg.shape).astype(np.float32)
    image = np.clip(image, cfg.hu_clip[0], cfg.hu_clip[1])
    return image.astype(np.float32), label.astype(np.int64)


def normalize_hu(image: np.ndarray, clip=(-200.0, 300.0)) -> np.ndarray:
    """Clip to an abdominal window and z-score -- a minimal nnU-Net-like norm."""
    img = np.clip(image, clip[0], clip[1])
    mean = float(img.mean())
    std = float(img.std()) + 1e-6
    return ((img - mean) / std).astype(np.float32)


# --------------------------------------------------------------------------- #
# Torch Datasets
# --------------------------------------------------------------------------- #
class SyntheticCTDataset(Dataset):
    """A deterministic synthetic dataset of abdominal-CT phantoms.

    Parameters
    ----------
    n_cases:
        Number of phantoms in this split.
    cfg:
        Phantom configuration.
    labeled:
        If False, ``label`` is returned as all -1 (ignore) to emulate the large
        *unlabeled* pool used by uncertainty-gated pseudo-labeling.
    base_seed:
        Phantom ``i`` uses ``base_seed + i`` so the dataset is reproducible and
        train/val/unlabeled splits never collide.
    """

    def __init__(
        self,
        n_cases: int,
        cfg: Optional[PhantomConfig] = None,
        labeled: bool = True,
        base_seed: int = 0,
    ) -> None:
        if not _HAS_TORCH:
            raise RuntimeError("PyTorch is required to use SyntheticCTDataset.")
        self.n_cases = int(n_cases)
        self.cfg = cfg or PhantomConfig()
        self.labeled = labeled
        self.base_seed = base_seed

    def __len__(self) -> int:
        return self.n_cases

    def __getitem__(self, idx: int) -> Dict[str, "torch.Tensor"]:
        rng = np.random.default_rng(self.base_seed + idx)
        image, label = generate_phantom(self.cfg, rng)
        image = normalize_hu(image, clip=self.cfg.hu_clip)
        img_t = torch.from_numpy(image)[None]  # (1, D, H, W)
        if self.labeled:
            lab_t = torch.from_numpy(label)
        else:
            lab_t = torch.full(label.shape, -1, dtype=torch.long)
        return {
            "image": img_t,
            "label": lab_t,
            "case_id": f"phantom_{self.base_seed + idx:05d}",
            "spacing": torch.tensor(self.cfg.spacing, dtype=torch.float32),
        }


def make_splits(
    cfg: Optional[PhantomConfig] = None,
    n_labeled: int = 24,
    n_val: int = 8,
    n_unlabeled: int = 48,
) -> Dict[str, "SyntheticCTDataset"]:
    """Build labeled / val / unlabeled splits with non-overlapping seeds.

    The seed ranges are disjoint so a phantom never appears in two splits. The
    *labeled << unlabeled* ratio mirrors the FLARE low-resource regime (e.g.
    FLARE22 used 50 labeled + 2000 unlabeled cases).
    """
    cfg = cfg or PhantomConfig()
    return {
        "labeled": SyntheticCTDataset(n_labeled, cfg, labeled=True, base_seed=0),
        "val": SyntheticCTDataset(n_val, cfg, labeled=True, base_seed=100_000),
        "unlabeled": SyntheticCTDataset(
            n_unlabeled, cfg, labeled=False, base_seed=200_000
        ),
    }


# --------------------------------------------------------------------------- #
# Real-data adapter stub (drop-in replacement when FLARE data is available)
# --------------------------------------------------------------------------- #
class NiftiCTDataset(Dataset):
    """Adapter stub for real NIfTI volumes (FLARE format).

    This is intentionally a *stub*: it documents the exact interface the rest of
    the pipeline expects so that, when the official FLARE 2026 data is released,
    only this class needs to be completed -- every training/eval script stays the
    same. The expected on-disk layout is::

        root/
          imagesTr/ caseXXXX_0000.nii.gz
          labelsTr/ caseXXXX.nii.gz      # organs 1..K, lesion K+1
          imagesUnlabeled/ ...           # optional unlabeled pool

    Real preprocessing (resample to target spacing, orientation fix, HU window,
    foreground crop) should be performed here or in a cached preprocessing step.
    """

    def __init__(self, root: str, split: str = "labeled", target_spacing=None):
        raise NotImplementedError(
            "NiftiCTDataset is a stub. Implement NIfTI loading + preprocessing "
            "(e.g. with nibabel/SimpleITK + nnU-Net-style resampling) when the "
            "official FLARE 2026 data is available. The synthetic SyntheticCTDataset "
            "exercises the full pipeline in the meantime."
        )
