"""Controlled landmark corruptions with independently keyed random streams."""

import numpy as np

from ..correspondences import DFL_LANDMARK_COUNT
from .configuration import Noise, rng


def perturb(clean, eligible, mapping, noise: Noise, *, seed, subject, observation):
    """Occlude, sample missing slots, add Gaussian noise, then displace outliers."""
    if clean.shape != (DFL_LANDMARK_COUNT, 2):
        raise ValueError("DeepFaceLab corruption requires the 68-slot ordering")
    regions = [entry.region.value for entry in mapping.entries]
    return perturb_regions(clean, eligible, regions, noise, seed=seed, subject=subject, observation=observation)


def perturb_regions(clean, eligible, regions, noise, *, seed, subject, observation, bias_by_region=None):
    """Apply the same corruption streams to an explicit observation schema."""
    count = len(regions)
    if (
        clean.shape != (count, 2) or clean.dtype not in (np.float32, np.float64)
        or not np.isfinite(clean).all()
        or eligible.shape != (count,) or eligible.dtype != np.bool_
    ):
        raise ValueError("Perturbations require finite (points, 2) pixels and a matching boolean mask")
    unknown = set(bias_by_region or {}) - set(regions)
    if unknown:
        raise ValueError(f"Unknown corruption regions: {sorted(unknown)}")
    occluded = eligible & np.isin(regions, noise.occlude)
    candidates = np.flatnonzero(eligible & ~occluded)
    if noise.missing + noise.outliers > len(candidates):
        raise ValueError("Too few eligible points for the requested missing and outlier counts")
    missing = np.zeros(count, dtype=bool)
    if noise.missing:
        missing[rng(seed, "missing", subject, observation).choice(
            candidates, size=noise.missing, replace=False,
        )] = True
    validity = eligible & ~missing & ~occluded
    observed = clean.copy()
    if noise.gaussian_px:
        offsets = rng(seed, "gaussian", subject, observation).normal(
            0, noise.gaussian_px, size=clean.shape,
        )
        observed[validity] += offsets[validity]
    for region, offset in (bias_by_region or {}).items():
        offset = np.asarray(offset, dtype=clean.dtype)
        if offset.shape != (2,) or not np.isfinite(offset).all():
            raise ValueError("Structured pixel biases require a finite XY offset per named region")
        observed[validity & (np.asarray(regions) == region)] += offset
    outliers = np.zeros(count, dtype=bool)
    if noise.outliers:
        indices = rng(seed, "outlier_indices", subject, observation).choice(
            np.flatnonzero(validity), size=noise.outliers, replace=False,
        )
        outliers[indices] = True
        offsets = rng(seed, "outlier_offsets", subject, observation)
        angles = offsets.uniform(0, 2 * np.pi, size=noise.outliers)
        radii = offsets.uniform(*noise.outlier_radius_px, size=noise.outliers)
        observed[indices] += radii[:, None] * np.column_stack((np.cos(angles), np.sin(angles)))
    offset_px = observed - clean
    if not np.isfinite(offset_px).all() or not np.isfinite(observed).all():
        raise ValueError("Configured noise produced nonfinite pixel values in the selected dtype")
    return {
        "observed": observed, "offset_px": offset_px, "validity": validity,
        "missing": missing, "occluded": occluded, "outliers": outliers,
    }
