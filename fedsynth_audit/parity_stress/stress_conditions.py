"""Controlled technical model-input stressors, not clinical scanner simulations."""
from __future__ import annotations
import hashlib
import numpy as np
from scipy import ndimage
from audit_common import require_model_arrays


def condition_arrays(base, mask, case_id):
    """Yield arms sequentially to bound RAM; preserve the historical noise RNG stream.

    Spatial filters act on the WHOLE baseline cube. Zero/restore happens AFTER
    filtering, making outside-background replacement an explicit second factor.
    No arm changes masks or renormalizes intensities after perturbation.
    """
    base = np.asarray(base, dtype=np.float32)
    mask = np.asarray(mask, dtype=np.float32)
    require_model_arrays(base, mask)
    if min(base.shape) < 2 or any(d % 2 for d in base.shape):
        raise ValueError("Half/down-up arms require even dimensions >=2")
    valid = mask != 0
    yield "baseline", base.copy(), {"filter": "none", "outside_policy": "original"}
    zero = base.copy()
    zero[~valid] = 0
    yield "background_zero", zero, {"filter": "none", "outside_policy": "zero"}
    seed = int(hashlib.sha256(case_id.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    for sigma in (0.03, 0.06):
        a = base.copy()
        a[valid] = np.clip(a[valid] + rng.normal(0, sigma, int(valid.sum())).astype(np.float32), 0, 1)
        yield f"noise_{sigma:.2f}", a, {"filter": "gaussian_noise_inside_mask", "sigma": sigma,
                "outside_policy": "original", "seed": seed, "rng_stream": "sequential_0.03_then_0.06"}
    for label in ("blur", "downup"):
        if label == "blur":
            filtered = ndimage.gaussian_filter(base, sigma=1.0, mode="nearest").astype(np.float32)
            spec = {"filter": "gaussian_whole_cube", "sigma_voxels": 1.0, "mode": "nearest"}
        else:
            small = ndimage.zoom(base, zoom=(0.5, 0.5, 0.5), order=1, mode="nearest", prefilter=False)
            filtered = ndimage.zoom(small, zoom=(2, 2, 2), order=1, mode="nearest", prefilter=False).astype(np.float32)
            spec = {"filter": "linear_half_then_double_whole_cube", "order": 1, "mode": "nearest",
                    "grid_mode": False, "prefilter": False}
        if filtered.shape != base.shape:
            raise ValueError("Unexpected down/up output shape")
        yield f"{label}_filter_only", filtered.copy(), {**spec, "outside_policy": "filtered"}
        a = filtered.copy()
        a[~valid] = 0
        yield f"{label}_filter_then_zero", a, {**spec, "outside_policy": "zero",
                "historical_alias": "blur_sigma_1.0" if label == "blur" else "downup_128"}
        a = filtered.copy()
        a[~valid] = base[~valid]
        yield f"{label}_filter_restore_background", a, {**spec, "outside_policy": "original"}


def input_difference(base, changed, mask):
    """Numbers quantify input changes only, never sCT performance."""
    diff = np.abs(np.asarray(changed, dtype=np.float64) - np.asarray(base, dtype=np.float64))
    result = {}
    for label, region in (("inside", mask != 0), ("outside", mask == 0)):
        values = diff[region]
        result[label] = {"n": int(values.size), "n_changed": int(np.count_nonzero(values)),
                         "mean_absolute": float(values.mean()) if values.size else None,
                         "max_absolute": float(values.max()) if values.size else None}
    return result

