"""Coordinate persistence tests, no synthetic fitting experiments."""
from hashlib import sha256
import numpy as np
import pytest
import torch
from persona_lab.fitting.schur import BlockVector
from persona_lab.fitting.sqp_checkpoint import save_checkpoint, load_checkpoint


@pytest.fixture
def example(tmp_path):
    p=BlockVector(torch.tensor([0.1,-0.0,1e-14],dtype=torch.float64),
                  torch.tensor([[2.345678901234567,-1e-25]],dtype=torch.float64))
    c={'input':'pinned','layout':{'names':['pose'],'widths':[2]}}
    path=tmp_path/'state.npz'
    h=save_checkpoint(path,p,context=c,iteration=301,damping=1e-8,objective=.000031,
                      details={'active_multipliers':[{'slack':1e-14,'multiplier':.1}]})
    return path,p,c,h


def restore(example,**overrides):
    path,p,c,h=example
    return load_checkpoint(path,**(dict(expected_sha256=h,context=c,template=p,
        minimum_damping=1e-8,maximum_damping=1e8)|overrides))


def test_exact_roundtrip(example):
    path,p,c,h=example
    got,meta=restore(example)
    for name in ('identity','local'):
        # Bitwise compare including signed zero.
        assert np.array_equal(getattr(got,name).numpy().view(np.uint64),getattr(p,name).numpy().view(np.uint64))
    assert meta['iteration']==301 and meta['damping']==1e-8
    assert meta['details']['active_multipliers'][0]['slack']==1e-14
    assert sha256(path.read_bytes()).hexdigest()==h


def test_corruption_rejected(example):
    path,p,c,h=example
    with path.open('ab') as stream: stream.write(b'corrupted')
    with pytest.raises(ValueError,match='SHA-256'): restore(example)


def test_context_rejected(example):
    with pytest.raises(ValueError,match='context'): restore(example,context={'input':'different'})


def test_shape_rejected(example):
    _,p,_,_=example
    wrong=BlockVector(p.identity,p.local[:,:1])
    with pytest.raises(ValueError,match='local'): restore(example,template=wrong)


def test_damping_outside_domain_rejected(example):
    with pytest.raises(ValueError,match='saved checkpoint state'): restore(example,minimum_damping=1e-7)


def test_no_overwrite(example):
    path,p,c,h=example
    with pytest.raises(FileExistsError):
        save_checkpoint(path,p,context=c,iteration=302,damping=1e-8,objective=0.,details={})
    assert sha256(path.read_bytes()).hexdigest()==h


def test_nonfinite_coordinates_rejected(tmp_path,example):
    _,p,c,_=example
    invalid=BlockVector(p.identity*float('nan'),p.local)
    with pytest.raises(ValueError,match='finite FP64'):
        save_checkpoint(tmp_path/'bad.npz',invalid,context=c,iteration=0,damping=1e-8,objective=0.,details={})
    assert not (tmp_path/'bad.npz').exists()
