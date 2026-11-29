"""Explicit, non-commercial Facepoints620 fitting input and paired diagnostics."""
from pathlib import Path
from dataclasses import replace
from hashlib import sha256

import numpy as np
import torch

from .benchmark.storage import digest_json, read_json, read_arrays, require_keys, write_json
from .camera import project
from .coordinates import gnm_to_frontal_axes
from .dense_dataset import load_dense_dataset
from .dense_observations import ModelAsset, ObservationPoint, ObservationSchema
from .dfl import DFLFaceSample, iter_dataset
from .facepoints_audit import native_rows
from .facepoints_contract import FACEPOINTS_CLASS_ORDER, FACEPOINTS_POINTS_SHA256
from .facepoints_inference import REVISION, WEIGHTS_SHA256, digest, point_rows
from .fitting.parameters import copy_camera
from .gnm_geometry import SparseHeadLandmarks
from .observations import LandmarkObservation
from .surface_correspondences import load_correspondences

SCHEMA = ObservationSchema("facepoints-620-dfl", 1, "aligned_pixels", tuple(
    ObservationPoint(f"fp:{i}", region) for i, region in enumerate(FACEPOINTS_CLASS_ORDER)))
ASSET = ModelAsset("1.0.0", f"https://huggingface.co/myned-ai/facepoints/tree/{REVISION}", WEIGHTS_SHA256)


def ordered_samples(path, ids):
    """Exact ID selection; never replace a missing or invalid sample."""
    ids = tuple(ids)
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Require nonempty unique ordered DFL observation IDs")
    wanted, found = set(ids), {}
    for sample in iter_dataset(path):
        if isinstance(sample, DFLFaceSample) and sample.sample_id in wanted:
            if sample.sample_id in found:
                raise ValueError(f"Duplicate selected DFL observation {sample.sample_id}")
            found[sample.sample_id] = sample
    if set(found) != wanted:
        raise ValueError(f"Missing selected DFL observations: {sorted(wanted - set(found))}")
    return tuple(found[i] for i in ids)


def verify_native_definition(mapping, rows, native):
    """Check every coefficient against the actual release, not a claimed digest."""
    if (mapping.schema != SCHEMA or mapping.source_sha256 != FACEPOINTS_POINTS_SHA256
            or len(rows) != 620 or len(native) != 620 or any(r['issues'] for r in native)):
        raise ValueError("Require all 620 authenticated native Facepoints locations")
    for e, r, n in zip(mapping.entries, rows, native, strict=True):
        loc = e.location
        if (e.point_id != f"fp:{r['index']}" or loc is None or loc.kind != "weighted_vertices"
                or loc.vertex_indices != tuple(r['vertices']) or loc.weights != tuple(r['weights'])
                or e.duplicate_of != n['duplicate_of'] or e.native_groups != tuple(n['native_groups'])
                or e.minimum_visibility is not None):
            raise ValueError(f"Facepoints mapping differs from published slot {r['index']}")


def read_uncertainty(directory, ids):
    """Preserve raw ordered pixel std; never convert it to visibility or weights."""
    directory = Path(directory)
    meta = read_json(directory / "uncertainty.json")
    path = directory / "uncertainty_px.npz"
    if (set(meta) != {"observation_ids", "unit", "sha256"} or meta['unit'] != 'pixels'
            or meta['observation_ids'] != list(ids) or meta['sha256'] != digest(path)):
        raise ValueError("Facepoints uncertainty provenance or ordering mismatch")
    std = read_arrays(path, {"std": (np.dtype('float64'), (len(ids), 620))})['std']
    if not (std > 0).all():
        raise ValueError("Facepoints uncertainty must be strictly positive")
    return std


def load_inputs(model, directory, mapping_path, release, images):
    """Load only the pinned release and the complete numerically audited input."""
    directory, release = Path(directory), Path(release)
    if model.reference.dtype != torch.float64:
        raise ValueError("Facepoints fitting requires the FP64 audited contract")
    if digest(release / 'points_gnm.json') != FACEPOINTS_POINTS_SHA256:
        raise ValueError("Facepoints point definition differs from the audited release")
    rows = point_rows(release)
    groups = dict(zip(model.head.vertex_group_names, model.head.vertex_groups.detach().cpu().numpy(), strict=True))
    native = native_rows(rows, model.triangles, groups, model.head.num_vertices)
    mapping = load_correspondences(mapping_path, SCHEMA)
    verify_native_definition(mapping, rows, native)
    bound = mapping.bind(model)
    if bound.slots != tuple(range(620)):
        raise ValueError("Require all published Facepoints slots")
    audit = read_json(directory / 'native_audit.json')
    geometry = audit['geometry_validation']
    limits = {'max_full_vs_published_m': 2e-12, 'max_sparse_vs_published_m': 2e-12,
              'max_batch_vs_single_m': 2e-12, 'max_sparse_vs_full_px': 2e-10,
              'max_elementwise_jacobian_error_px': 2e-9}
    if (audit['model'] != model.metadata or audit['binder_passed'] is not True
            or audit['structurally_admissible'] != 620 or audit['duplicate_count'] != 11
            or audit['mapping_sha256'] != digest_json(mapping.to_record())
            or not isinstance(geometry, dict) or geometry['passed'] is not True
            or geometry['point_count'] != 620 or geometry['views'] != 3
            or geometry['jacobian_shape'] != [620, 2, 643]
            or any(type(geometry[k]) not in (int, float) or not 0 <= geometry[k] <= v for k,v in limits.items())):
        raise ValueError("Facepoints native numerical audit is missing or incompatible")
    dataset = load_dense_dataset(directory, schema=SCHEMA, provider='facepoints', provider_version='1.0.0',
                                 asset=ASSET, device=model.reference.device, dtype=model.reference.dtype)
    config = dataset.configuration
    expected = {'revision': REVISION, 'weights_sha256': WEIGHTS_SHA256, 'points_sha256': FACEPOINTS_POINTS_SHA256,
                'config_sha256': digest(release / 'model/config.json'), 'dataset_sha256': digest(images)}
    if any(config.get(k) != v or audit['provider'].get(k) != v for k,v in expected.items()):
        raise ValueError("Facepoints dataset/audit/release provenance differs")
    ids = tuple(a.observation_id for a in dataset.attempts)
    observations = dataset.select(ids)
    if audit['successes'] != len(ids) or audit['failure_count'] != 0:
        raise ValueError("Facepoints audit must cover every selected observation")
    std = read_uncertainty(directory, ids)
    samples = ordered_samples(images, ids)
    for obs, sample in zip(observations, samples, strict=True):
        if (obs.source.reference != sample.image_ref or obs.source.sha256 != sha256(sample.read_image_bytes()).hexdigest()
                or (obs.image_size.width, obs.image_size.height) != tuple(sample.image_size)
                or not bool(obs.validity.all()) or any(getattr(obs, k) is not None for k in
                    ('weights', 'visibility', 'confidence', 'presence', 'known_camera', 'camera_initialization'))):
            raise ValueError(f"Facepoints equal-weight complete raster protocol violated: {obs.observation_id}")
    return dataset, mapping, std, samples


def apply_measurement_weights(observations, path):
    """Apply explicit user-supplied masks and weights to authenticated raster coordinates."""
    records = read_json(path)
    require_keys(records, {observation.observation_id for observation in observations},
                 "Explicit Facepoints weighting")
    result = []
    for observation in observations:
        identifier = observation.observation_id
        record = records[identifier]
        require_keys(record, {"validity", "weights"}, f"Facepoints weights for {identifier}")
        validity, weights = record["validity"], record["weights"]
        count = len(observation.schema.points)
        if (not isinstance(validity, list) or len(validity) != count or any(type(item) is not bool for item in validity)
                or not isinstance(weights, list) or len(weights) != count
                or any(type(item) not in (int, float) for item in weights)):
            raise ValueError(f"{identifier} requires a boolean mask and numeric weight for each published slot")
        mask = observation.validity.new_tensor(validity)
        result.append(replace(observation, validity=observation.validity & mask,
                              weights=observation.landmarks.new_tensor(weights)))
    return tuple(result)


def residual_statistics(values):
    """Euclidean pixel residuals, one denominator per point, no robust trimming."""
    values = np.asarray(values)
    if values.size == 0 or values.shape[-1] != 2 or not np.isfinite(values).all():
        raise ValueError("Invalid paired pixel residuals")
    d = np.linalg.norm(values, axis=-1)
    return {'count': int(d.size), 'rms_px': float(np.sqrt(np.mean(d*d))),
            'mean_px': float(d.mean()), 'median_px': float(np.median(d)),
            'p95_px': float(np.quantile(d, .95)), 'max_px': float(d.max())}


@torch.no_grad()
def paired_residuals(model, state, sparse, dense, mapping):
    """Evaluate both reference systems at the same fitted states, without refitting."""
    gnm = SparseHeadLandmarks(model.head)
    fp = mapping.bind(model).sparse_geometry(model)
    dfl_errors, fp_errors = [], []
    for i, (a,b) in enumerate(zip(sparse,dense,strict=True)):
        if a.observation_id != b.observation_id or a.image_size != b.image_size:
            raise ValueError('Paired observation order or raster differs')
        camera = copy_camera(state.cameras[i], device=model.reference.device)
        args = tuple(model.tensor(v) for v in (state.identity, state.expression[i], state.rotations[i], state.translation[i]))
        pairs = a.landmark_pairs(project(gnm_to_frontal_axes(gnm(*args)), camera))
        if len(pairs.observed) != 68 or not bool(b.validity.all()):
            raise ValueError('Paired protocol requires all 68 and 620 slots')
        dfl_errors.append((pairs.projected-pairs.observed).cpu().numpy())
        fp_errors.append((project(gnm_to_frontal_axes(fp(*args)), camera)-b.landmarks).cpu().numpy())
    return {'dfl68': np.stack(dfl_errors), 'facepoints620': np.stack(fp_errors)}


def summarize_residuals(arrays):
    return {key: {'overall': residual_statistics(value),
                  'by_view': [residual_statistics(row) for row in value],
                  **({'by_region': {region: residual_statistics(value[:, [r == region for r in FACEPOINTS_CLASS_ORDER]])
                                   for region in dict.fromkeys(FACEPOINTS_CLASS_ORDER)}} if key == 'facepoints620' else {})}
            for key, value in arrays.items()}
