"""Full-space coefficient errors and homologous-vertex metric errors."""

import numpy as np


def _scalar_stats(delta):
    if delta.size == 0:
        return {"count": 0, "rmse": None, "max_abs": None}
    return {"count": int(delta.size), "rmse": float(np.sqrt(np.mean(delta**2))),
            "max_abs": float(np.max(np.abs(delta)))}


def coefficient_metrics(predicted, truth, names, groups, trainable):
    """Always retain errors in the full native order, including fixed coordinates."""
    predicted, truth = np.asarray(predicted), np.asarray(truth)
    if (predicted.shape != truth.shape or predicted.shape[-1] != len(names)
            or not np.isfinite(predicted).all() or not np.isfinite(truth).all()):
        raise ValueError("Invalid full-native coefficient arrays")
    delta = predicted - truth
    train = [i for i, name in enumerate(names) if name in trainable]
    fixed = [i for i, name in enumerate(names) if name not in trainable]
    def record(values):
        return {"overall": _scalar_stats(values),
                "groups": {key: _scalar_stats(values[..., list(indices)]) for key, indices in groups.items()},
                "trainable": _scalar_stats(values[..., train]), "fixed": _scalar_stats(values[..., fixed])}
    return record(delta) | {"signed_error_native_order": delta.tolist(),
                            "per_observation": [record(row) for row in delta] if delta.ndim == 2 else None}


def vertex_metrics(predicted, truth, groups):
    if (predicted.shape != truth.shape or predicted.ndim != 2 or predicted.shape[1] != 3
            or not np.isfinite(predicted).all() or not np.isfinite(truth).all()):
        raise ValueError("Invalid homologous native meshes")
    distance = np.linalg.norm(predicted - truth, axis=-1) * 1000.
    def record(values):
        return {"vertices": len(values), "rms_mm": float(np.sqrt(np.mean(values**2))) if len(values) else None,
                "mean_mm": float(np.mean(values)) if len(values) else None,
                "max_mm": float(values.max()) if len(values) else None}
    return {"full": record(distance), "groups": {name: record(distance[mask]) for name, mask in groups.items()}}
