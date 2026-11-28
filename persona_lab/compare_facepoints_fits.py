"""Paired evaluation of the restricted DFL68 and Facepoints620 real fits."""
import argparse
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from .benchmark.model import load_benchmark_model
from .benchmark.storage import digest_json, digest_arrays, publish_directory, write_json
from .facepoints_fit import SCHEMA, load_inputs, paired_residuals, read_uncertainty, summarize_residuals
from .facepoints_inference import digest, load_selection
from .fitting.results import load_result
from .fitting.diagnostics import _overlay
from .observations import LandmarkObservation


def verify_pair(sparse, dense, ids, mapping, directory, images):
    if (sparse.observation_ids != tuple(ids) or dense.observation_ids != tuple(ids)
            or sparse.config != dense.config or sparse.selection != dense.selection
            or sparse.dtype != 'float64' or dense.dtype != 'float64' or sparse.device != dense.device
            or sparse.model != dense.model or sparse.final is None or dense.final is None):
        raise ValueError('Require two completed parameter snapshots with identical config, model, device and ordered IDs')
    if 'dense_observations' in sparse.runtime or dense.runtime.get('dense_observations', {}).get('schema') != SCHEMA.identifier:
        raise ValueError('Expected DFL68 and Facepoints620 fit results respectively')
    actual = dense.runtime['dense_observations']
    if (actual['ordered_point_count'], actual['mapped_point_count'], actual['correspondences_sha256']) != (
            620, 620, digest_json(mapping.to_record())):
        raise ValueError('Dense fit used different native correspondences')
    for result in (sparse, dense):
        if result.runtime['input']['dataset_sha256'] != digest(images):
            raise ValueError('Fit source ZIP digest differs')
    source = dense.runtime['input']
    if (source['manifest_sha256'] != digest(directory / 'manifest.json')
            or source['uncertainty_sha256'] != digest(directory / 'uncertainty_px.npz')):
        raise ValueError('Facepoints evaluation dataset differs from fit input')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('dfl-fit', 'facepoints-fit', 'dense-input', 'facepoints-release', 'images', 'selection', 'model-file', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--device', required=True)
    p.add_argument('--overlays', type=int, default=0, help='same view indices for both fits and phases')
    a = p.parse_args(argv)
    try:
        ids = load_selection(a.selection, a.images)
        if not 0 <= a.overlays <= len(ids):
            raise ValueError("Overlay count must be between zero and the number of paired views")
        model = load_benchmark_model(a.model_file, dtype='float64', device=a.device)
        dataset, mapping, std, samples = load_inputs(model, a.dense_input,
            a.dense_input / 'published_correspondences.json', a.facepoints_release, a.images)
        dense = dataset.select(ids)
        sparse = tuple(LandmarkObservation.from_dfl(s, dtype=model.reference.dtype, device=model.reference.device) for s in samples)
        if tuple(o.observation_id for o in sparse) != tuple(ids):
            raise ValueError('Audited dataset does not match the exact V7 selection order')
        results = {'dfl68_fit': load_result(a.dfl_fit, model=model),
                   'facepoints620_fit': load_result(a.facepoints_fit, model=model)}
        verify_pair(*results.values(), ids, mapping, a.dense_input, a.images)
        if not np.array_equal(read_uncertainty(a.facepoints_fit, ids), std):
            raise ValueError('Fit uncertainty archive differs from the audited measurements')
        report = {'format': 'personalab-facepoints-paired-fit-v1', 'observation_ids': ids,
                  'model': model.metadata, 'evaluation_device': str(model.reference.device),
                  'config': results['dfl68_fit'].config.to_dict(), 'mapping_sha256': digest_json(mapping.to_record()),
                  'dataset_sha256': digest(a.images), 'selection_sha256': digest(a.selection),
                  'limitations': ['Both references are detector measurements, not ground-truth geometry.',
                    'Training images are reused for evaluation; this is not a held-out experiment.',
                    'Occluded landmarks and duplicated detector slots are included; uncertainty is not calibrated.',
                    'No inference about full-native recovery follows from the restricted V7 fit.'], 'fits': {}}
        arrays = {'facepoints_std_px': std}
        for label, result in results.items():
            entry = {'status': result.status, 'reason': result.reason, 'runtime': result.runtime,
                     'identity_rms': float(np.sqrt(np.mean(result.final.identity**2))), 'phases': {}}
            for phase in ('initial', 'final'):
                errors = paired_residuals(model, getattr(result, phase), sparse, dense, mapping)
                entry['phases'][phase] = summarize_residuals(errors)
                own = 'dfl68' if label == 'dfl68_fit' else 'facepoints620'
                measured = entry['phases'][phase][own]['overall']
                saved = getattr(result, phase + '_reprojection').overall
                if measured['count'] != saved.eligible_count or not np.isclose(
                        measured['rms_px'], saved.rms_px, atol=1e-7, rtol=0):
                    raise ValueError(f'Paired reprojection does not reproduce the saved objective: {label}, {phase}')
                arrays.update({f'{label}__{phase}__{key}_residual_px': value for key,value in errors.items()})
            report['fits'][label] = entry
        report['residual_arrays_sha256'] = digest_arrays(arrays)
        with publish_directory(a.output, completion='paired_report.json') as stage:
            overlay_indices = np.linspace(0, len(ids)-1, a.overlays, dtype=int).tolist() if a.overlays else []
            report['mesh_overlay_ids'] = [ids[i] for i in overlay_indices]
            for i in overlay_indices:
                with Image.open(BytesIO(samples[i].read_image_bytes())) as source:
                    image = source.convert('RGB')
                for label, result in results.items():
                    for phase in ('initial', 'final'):
                        _overlay(stage / f'{label}_{i+1:04d}_{phase}.png', model, result,
                                 getattr(result, phase), sparse[i], i, phase, image)
            np.savez_compressed(stage / 'paired_residuals.npz', **arrays)
            write_json(stage / 'paired_report.json', report)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        p.exit(1, f'{p.prog}: {error}\n')


if __name__ == '__main__':
    main()
