"""Atomic, authenticated-by-caller FP64 SQP coordinate checkpoints.

The caller verifies the exact source fit, model, input and implementation context.
No camera or rotation re-encoding is used when restoring a checkpoint.
"""
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np
import torch

from .schur import BlockVector


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def file_digest(path):
    with Path(path).open('rb') as stream:
        return sha256(stream.read()).hexdigest()


def _arrays(point):
    arrays = {name: getattr(point, name).detach().cpu().numpy().copy()
              for name in ('identity', 'local')}
    if any(a.dtype != np.float64 or not np.isfinite(a).all() for a in arrays.values()):
        raise ValueError('Checkpoint requires finite FP64 coordinates')
    return arrays


def save_checkpoint(path, point, *, context, iteration, damping, objective, details):
    path = Path(path)
    if type(iteration) is not int or iteration < 0 or not math.isfinite(damping) or damping <= 0 or not math.isfinite(objective):
        raise ValueError('Invalid checkpoint iteration, damping or objective')
    metadata = {'version': 1, 'context': context, 'iteration': iteration,
                'damping': damping, 'objective': objective, 'details': details}
    arrays = _arrays(point)
    # Write a complete temporary file on the same filesystem. Link without
    # overwriting: a checkpoint name is immutable, including on concurrent runs.
    fd, temp = tempfile.mkstemp(prefix='.checkpoint-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            np.savez_compressed(stream, **arrays, metadata=np.asarray(_json(metadata)))
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temp, path)
    finally:
        os.unlink(temp)
    return file_digest(path)


def load_checkpoint(path, *, expected_sha256, context, template, minimum_damping, maximum_damping,
                    legacy_seed=False):
    # Hash and parse the same bytes, rather than reopening an authenticated path.
    import io
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != expected_sha256:
        raise ValueError('Checkpoint SHA-256 mismatch')
    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        if set(archive.files) != {'identity', 'local', 'metadata'}:
            raise ValueError('Invalid checkpoint arrays')
        metadata = json.loads(archive['metadata'].item())
        if set(metadata) != {'version','context','iteration','damping','objective','details'} or metadata['version'] != 1:
            raise ValueError('Unsupported checkpoint metadata')
        stored = metadata['context']
        if legacy_seed:
            def nonlinear(settings):
                return ("periocular_reference_sha256" in settings
                        or settings.get("periocular_contact_only") is True)

            if not nonlinear(context['config']) or nonlinear(stored['config']):
                raise ValueError('A legacy seed must precede the nonlinear periocular domain')
            # A deliberately migrated seed still authenticates the source fit,
            # model, selected coordinates and every source data digest. Its
            # old implementation and local installation paths can differ.
            def migration_key(value):
                settings = {k: v for k, v in value['config'].items()
                            if not k.startswith('periocular_') and k != 'dental_envelope'}
                return dict({k: v for k, v in value.items() if k != 'implementation_sha256'}, config=settings)
            stored, context = migration_key(stored), migration_key(context)
        if _json(stored) != _json(context):
            raise ValueError('Checkpoint context differs from verified inputs or solver')
        iteration, damping, objective = (metadata[k] for k in ('iteration','damping','objective'))
        if (type(iteration) is not int or iteration < 0 or type(damping) not in (int,float)
                or not math.isfinite(damping) or not minimum_damping <= damping <= maximum_damping
                or type(objective) not in (int,float) or not math.isfinite(objective)):
            raise ValueError('Invalid saved checkpoint state')
        arrays = []
        for name in ('identity','local'):
            arr, target = archive[name], getattr(template,name)
            if arr.dtype != np.float64 or arr.shape != tuple(target.shape) or not np.isfinite(arr).all():
                raise ValueError(f'Invalid checkpoint {name}')
            arrays.append(torch.from_numpy(arr.copy()).to(device=target.device))
    return BlockVector(*arrays), metadata
