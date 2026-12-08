"""Array-only utilities; no clinical or native-space interpretation is implied."""
from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
from pathlib import Path

import numpy as np

MODEL_SHA256 = "52837d959b844bf83664d7e1e575d1a5f8cfbbec29bf1d52f3e59cc688d99fda"
UPSTREAM_COMMIT = "6dbc764e38ee71756b408cc9257ff6e26bfdc449"
ANALYSIS_VERSION = "FedSynthCT-parity-stress-20261208-v1"


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def environment():
    packages = {}
    for package in ("numpy", "scipy", "SimpleITK", "onnx", "onnxruntime", "torch", "monai"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    return {"python": sys.version, "platform": platform.platform(), "packages": packages}


class Recorder:
    """Stores lossless float32 arrays and a manifest in a NEW output directory."""
    def __init__(self, path, metadata):
        self.path = Path(path)
        if self.path.exists() and any(self.path.iterdir()):
            raise FileExistsError(f"Refusing to overwrite nonempty output directory: {self.path}")
        self.path.mkdir(parents=True, exist_ok=True)
        self.metadata = dict(metadata)
        self.metadata.update(analysis_version=ANALYSIS_VERSION, environment=environment(), stages={})
        self.flush("incomplete")

    def save(self, name, array, space="model_array_zyx"):
        if not name.replace("_", "").isalnum():
            raise ValueError("Invalid stage name")
        if name in self.metadata["stages"]:
            raise ValueError(f"Duplicate stage: {name}")
        arr = np.asarray(array, dtype=np.float32)
        if arr.ndim != 3:
            raise ValueError(f"Expected a 3D array for {name}, got {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite values in stage {name}; do not silently repair")
        target = self.path / f"{name}.npy"
        with target.open("wb") as f:
            np.save(f, arr, allow_pickle=False)
        self.metadata["stages"][name] = {
            "path": target.name, "sha256": sha256(target), "shape": list(arr.shape),
            "dtype": str(arr.dtype), "space": space, "bytes": target.stat().st_size,
            "min": float(arr.min()), "max": float(arr.max()),
        }
        self.flush("incomplete")
        return arr

    def flush(self, status):
        self.metadata["status"] = status
        write_json(self.path / "manifest.json", self.metadata)


def input_files(case_dir):
    return {name: {"basename": f"{name}.nii.gz", "sha256": sha256(Path(case_dir) / f"{name}.nii.gz")}
            for name in ("mr", "ct", "mask") if (Path(case_dir) / f"{name}.nii.gz").is_file()}


def save_case_npz(path, ct, mr, mask, planes):
    arrays = {"ct": ct, "mr": mr, "mask": mask, **{k: planes[k] for k in ("plane0", "plane1", "plane2")}}
    shape = np.asarray(mr).shape
    if any(np.asarray(v).shape != shape for v in arrays.values()):
        raise ValueError("Case NPZ requires all arrays on the same grid")
    for name, value in arrays.items():
        if not np.isfinite(value).all():
            raise ValueError(f"Non-finite values in {name}")
    with Path(path).open("wb") as f:
        np.savez_compressed(f, **{k: np.asarray(v, dtype=np.float32) for k, v in arrays.items()})


def write_cases_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["case_id", "center", "npz_path"])
        writer.writeheader()
        writer.writerows(rows)


def require_model(path):
    actual = sha256(path)
    if actual != MODEL_SHA256:
        raise ValueError(f"Model SHA256 mismatch: {actual}")
    return actual


def geometry_itk(img):
    return {"size_xyz": list(img.GetSize()), "spacing_xyz": list(img.GetSpacing()),
            "origin_lps_xyz": list(img.GetOrigin()), "direction_lps": list(img.GetDirection())}


def require_binary_mask(mask):
    arr = np.asarray(mask)
    if not np.isfinite(arr).all() or not np.isin(arr, (0, 1)).all() or not np.any(arr == 1):
        raise ValueError("Native mask must be nonempty binary 0/1; fractional MODEL-space edges are allowed later")


def require_model_arrays(mr, mask):
    if np.asarray(mr).shape != np.asarray(mask).shape or np.asarray(mr).ndim != 3:
        raise ValueError("MRI and mask must have the same 3D shape")
    if not np.isfinite(mr).all() or not np.isfinite(mask).all():
        raise ValueError("MRI and mask must be finite")
    if float(np.min(mask)) < 0 or float(np.max(mask)) > 1 or not np.any(mask != 0):
        raise ValueError("Model mask must be nonempty and in [0,1]")

