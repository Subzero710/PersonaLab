"""Exact input and paired metric contract; no private assets required."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from persona_lab import facepoints_fit as fp
from persona_lab.benchmark.storage import write_json, digest_json
from persona_lab.facepoints_inference import digest
from persona_lab.compare_facepoints_fits import verify_pair
from test_facepoints_surface import fixture_mapping


def test_exact_ordered_dfl_selection(monkeypatch):
    class Sample:
        def __init__(self, identifier):
            self.sample_id = identifier
    monkeypatch.setattr(fp, 'DFLFaceSample', Sample)
    a,b = Sample('a'),Sample('b')
    monkeypatch.setattr(fp, 'iter_dataset', lambda _: iter((a, object(), b)))
    assert fp.ordered_samples('fixture', ['b','a']) == (b,a)
    with pytest.raises(ValueError, match='Missing'):
        fp.ordered_samples('fixture', ['a','c'])
    with pytest.raises(ValueError, match='unique'):
        fp.ordered_samples('fixture', ['a','a'])
    monkeypatch.setattr(fp, 'iter_dataset', lambda _: iter((a,a,b)))
    with pytest.raises(ValueError, match='Duplicate'):
        fp.ordered_samples('fixture', ['a','b'])


def test_published_coefficients_and_aliases_checked():
    _, mapping = fixture_mapping()
    rows = [{'index':i,'vertices':list(e.location.vertex_indices),'weights':list(e.location.weights)}
            for i,e in enumerate(mapping.entries)]
    native = [{'issues': [], 'duplicate_of':e.duplicate_of,'native_groups':list(e.native_groups)} for e in mapping.entries]
    fp.verify_native_definition(mapping, rows, native)
    bad = list(rows)
    bad[0] = dict(rows[0],weights=[.3,.2,.499999])
    with pytest.raises(ValueError, match='slot 0'):
        fp.verify_native_definition(mapping, bad, native)
    entries = list(mapping.entries)
    entries[591] = replace(entries[591], duplicate_of=None)
    with pytest.raises(ValueError, match='slot 591'):
        fp.verify_native_definition(replace(mapping, entries=tuple(entries)), rows, native)
    with pytest.raises(ValueError, match='620'):
        fp.verify_native_definition(mapping, rows[:-1], native[:-1])


def test_uncertainty_exact_and_reject_order_digest_and_values(tmp_path):
    ids = ['b','a']
    path = tmp_path / 'uncertainty_px.npz'
    values = np.arange(1,1241,dtype=np.float64).reshape(2,620)
    np.savez_compressed(path,std=values)
    meta = {'observation_ids':ids,'unit':'pixels','sha256':digest(path)}
    write_json(tmp_path / 'uncertainty.json', meta)
    np.testing.assert_array_equal(fp.read_uncertainty(tmp_path,ids), values)
    with pytest.raises(ValueError,match='ordering'):
        fp.read_uncertainty(tmp_path,ids[::-1])
    values[0,0] = 0
    np.savez_compressed(path,std=values)
    with pytest.raises(ValueError,match='provenance'):
        fp.read_uncertainty(tmp_path,ids)
    write_json(tmp_path / 'uncertainty.json', dict(meta,sha256=digest(path)))
    with pytest.raises(ValueError,match='positive'):
        fp.read_uncertainty(tmp_path,ids)


def test_residual_metrics_count_all_slots_and_regions():
    a = np.zeros((2,68,2)); a[0,0] = [3,4]
    b = np.zeros((2,620,2)); b[...,0] = 3; b[...,1] = 4
    report = fp.summarize_residuals({'dfl68':a,'facepoints620':b})
    assert report['dfl68']['overall']['count'] == 136
    assert report['dfl68']['overall']['rms_px'] == pytest.approx(5/np.sqrt(136))
    assert report['facepoints620']['overall']['rms_px'] == 5
    assert report['facepoints620']['overall']['count'] == 1240
    assert report['facepoints620']['by_region']['iris']['count'] == 4
    assert sum(x['count'] for x in report['facepoints620']['by_region'].values()) == 1240
    with pytest.raises(ValueError): fp.residual_statistics(np.array([[np.nan,1]]))


def test_paired_provenance_rejects_different_inputs(tmp_path):
    _, mapping = fixture_mapping()
    images = tmp_path/'images.zip'; images.write_bytes(b'fixture')
    manifest = tmp_path/'manifest.json'; manifest.write_bytes(b'manifest')
    uncertainty = tmp_path/'uncertainty_px.npz'; uncertainty.write_bytes(b'std')
    ids = ('b','a')
    common = dict(observation_ids=ids, config='same', selection='same', dtype='float64', device='cpu', model={},final=object())
    source = {'dataset_sha256':digest(images)}
    sparse = SimpleNamespace(**common, runtime={'input':source})
    dense = SimpleNamespace(**common,runtime={'input':source|{'manifest_sha256':digest(manifest),'uncertainty_sha256':digest(uncertainty)},
        'dense_observations':{'schema':fp.SCHEMA.identifier,'ordered_point_count':620,'mapped_point_count':620,
                              'correspondences_sha256':digest_json(mapping.to_record())}})
    verify_pair(sparse,dense,ids,mapping,tmp_path,images)
    dense.config = 'different'
    with pytest.raises(ValueError,match='identical config'):
        verify_pair(sparse,dense,ids,mapping,tmp_path,images)
    dense.config = sparse.config
    dense.observation_ids = ids[::-1]
    with pytest.raises(ValueError,match='ordered IDs'):
        verify_pair(sparse,dense,ids,mapping,tmp_path,images)
    dense.observation_ids = ids
    uncertainty.write_bytes(b'changed')
    with pytest.raises(ValueError,match='dataset differs'):
        verify_pair(sparse,dense,ids,mapping,tmp_path,images)
