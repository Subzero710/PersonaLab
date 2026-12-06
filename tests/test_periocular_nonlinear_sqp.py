"""Native derivative and SQP contract regressions for nonlinear periocular rows."""
from types import SimpleNamespace
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from persona_lab.fitting.configuration import FitConfig
from persona_lab.fitting.dental_boundary_rows import SelectedRows
from persona_lab.fitting.periocular_restore import restore
from persona_lab.fitting.schur import BlockVector
from persona_lab.fitting.sqp import InequalityBlock, _scales, kkt, repair_candidate, solve_dual_qp
from persona_lab.fitting.sqp_checkpoint import load_checkpoint, save_checkpoint
from persona_lab.fitting.square_root import SquareRootBlocks
from persona_lab.periocular.geometry import dihedral_circle, gram


DTYPE = torch.float64


@pytest.mark.parametrize("scale", [0.8, 1., 1.4])
def test_spectral_direction_and_signed_dihedral_vjps(scale):
    triangle = torch.tensor([[0., 0, 0], [1., 0, 0], [0., 1, 0], [0., -1, 0.1]], dtype=DTYPE)
    observed = (triangle * scale).requires_grad_()
    direction = torch.tensor([2., 1.], dtype=DTYPE)
    direction = direction / direction.norm()

    def measure(x):
        c, s = dihedral_circle(x, torch)
        return torch.stack((direction @ gram(triangle[:3], x[:3], torch) @ direction, c, s))

    dx = torch.randn(observed.shape, dtype=DTYPE, generator=torch.Generator().manual_seed(23))
    _, vjp = torch.autograd.functional.jvp(measure, observed, dx)
    h = 2e-6
    numerical = (measure(observed + h * dx) - measure(observed - h * dx)) / (2 * h)
    torch.testing.assert_close(vjp, numerical, atol=1e-8, rtol=2e-8)


def _problem():
    tensor = lambda v: torch.tensor(v, dtype=DTYPE)
    system = SquareRootBlocks.create(tensor([[[1., 0.], [0., 1.]],
                                             [[1., 0.], [0., 1.]]]),
                                     tensor([[0., -2.], [0., 0.]]), 1, 1)
    return tensor, system


def test_dynamic_observation_row_participates_in_qp_and_kkt():
    from persona_lab.fitting.sqp import BlockQR
    f, system = _problem()
    row = SelectedRows(f([0.]), f([[0.]]), f([[-1.]]), 0, 'periocular_contact',
                       ((0, 'contact', 'left', 'triangle_support', 10, 20, False),))
    scales = _scales(system, [row], 1e-12)
    factor = BlockQR(system, scales, 1e-6)
    _, step, active, multiplier = solve_dual_qp(factor, [row])
    assert active == [(0, 0)]
    assert float(multiplier[0]) > 0
    assert abs(float(step.local[0, 0])) < 2e-10
    certificate = kkt(system, scales, [row], active, multiplier)
    assert certificate['complementarity'] < 1e-12
    assert certificate['active_multipliers'][0]['branch_key'][2] == 'left'


def test_nonlinear_repair_refreshes_normals(monkeypatch):
    from contextlib import nullcontext
    import persona_lab.fitting.dental_boundary_rows as dental_rows

    f, _ = _problem()
    fixed = [InequalityBlock(f([1.]), f([[0.]]), None, 'dental') for _ in range(4)]
    factor = SimpleNamespace(target=f([0.]), step=lambda w: BlockVector(w, f([[0.]])),
                             row=lambda a,b,c: a)
    call = []

    def lin(parameters, layout, at, cuts):
        x = at.identity[0]
        call.append(float(x))
        return [SelectedRows((1-x.square())[None] - 1e-12, (-2*x).reshape(1,1), None, None,
                             'periocular_stretch_upper', ((None, 'stretch_upper', 'left', 2, (), True),))]

    def snapshot(at, proposed):
        debt = max(0., float(at.identity.square()[0] - 1.))
        return SimpleNamespace(violation=debt, feasible=debt == 0., cuts={})

    def evaluate(w):
        at = factor.step(w)
        return at, at, None, fixed

    monkeypatch.setattr(dental_rows, 'selected_dental_rows', lambda *args: [])
    monkeypatch.setattr(dental_rows, 'violated_dental_keys', lambda *args: set())
    parameters = SimpleNamespace(values=lambda: None, periocular=SimpleNamespace(linearize=lin))
    layout = SimpleNamespace(unpack=lambda b,p: p)
    run = SimpleNamespace(time=lambda _: nullcontext(), jacobian_evaluations=0)
    initial = f([1.5])
    result = repair_candidate(factor, initial, factor.step(initial), None, fixed, evaluate,
                              None, parameters, layout, run, snapshot=snapshot)
    assert snapshot(result[0], None).feasible
    assert len(set(call)) >= 2


def test_restoration_is_an_explicit_separate_phase(monkeypatch):
    from contextlib import nullcontext
    import persona_lab.fitting.periocular_restore as module

    f, system = _problem()
    point = BlockVector(f([.6]), f([[0.], [0.]]))
    native = [InequalityBlock(f([1.]), f([[0.]]), None, 'dental') for _ in range(4)]
    def snap(at):
        v = max(0., float(at.identity[0] - .2))
        return SimpleNamespace(violation=v, feasible=v == 0., cuts={})
    domain = SimpleNamespace(
        linearize=lambda params, layout, p, cuts: [
            SelectedRows(f([.2 - float(p.identity[0]) - 1e-12]), f([[-1.]]), None, None, 'periocular_stretch_upper', ())],
        snapshot=lambda p,v: snap(v),
        swept=lambda *a, **k: {'feasible': True})
    monkeypatch.setattr(module, 'square_root_blocks', lambda *a, **k: system)
    monkeypatch.setattr(module, 'dental_blocks', lambda *a: list(native))
    monkeypatch.setattr(module, '_dental_values', lambda *a: [])
    monkeypatch.setattr(module, '_exact_blocks', lambda *a: native)
    layout = SimpleNamespace(unpack=lambda b,p: p, commit=lambda *a: None)
    parameters = SimpleNamespace(values=lambda: None,
        dental=SimpleNamespace(metrics=None, linearize=lambda *a: None, evaluate=lambda *a: None),
        ocular=SimpleNamespace(linearize=lambda *a: [], report=lambda *a, **k: {'feasible': True}),
        periocular=domain, config=SimpleNamespace(periocular_restoration_iterations=5,
            lm=SimpleNamespace(diagonal_floor=1e-12, initial_damping=1e-6)))
    run = SimpleNamespace(dental_trace={}, time=lambda _: nullcontext(), jacobian_evaluations=0, operations=None)
    written = []
    restored, state, status, _ = restore(None, None, parameters, layout, point, snap(point), run,
                                            on_update=lambda *args: written.append(args))
    assert status == 'feasible' and state.feasible and written
    assert float(restored.identity[0]) <= .2
    assert run.dental_trace['periocular_restoration']['iterations'][-1]['accepted']


def test_reference_must_be_explicit_and_authenticated():
    with pytest.raises(ValueError, match="both the reviewed reference"):
        FitConfig(periocular_reference="missing.json")
    with pytest.raises(ValueError, match="native ocular and dental"):
        FitConfig(periocular_reference="missing.json", periocular_reference_sha256="a"*64)


def test_checkpoint_context_protects_the_reference_and_legacy_seed(tmp_path):
    f, _ = _problem()
    point = BlockVector(f([0.2]), f([[1.], [2.]]))
    old = dict(config={'dental_envelope': 'old', 'dental_envelope_sha256': 'c'*64},
               input_hashes={'images': 'b'*64}, implementation_sha256={'sqp.py': 'old'})
    new = dict(old, config=dict(old['config'], dental_envelope='new', periocular_reference_sha256='a'*64))
    path = tmp_path / 'old.npz'
    checksum = save_checkpoint(path, point, context=old, iteration=320, damping=1e-6,
                               objective=0.1, details={'phase': 'input'})
    args = dict(expected_sha256=checksum, context=new, template=point,
                minimum_damping=1e-8, maximum_damping=1.)
    with pytest.raises(ValueError, match="context"):
        load_checkpoint(path, **args)
    reopened, meta = load_checkpoint(path, **args, legacy_seed=True)
    torch.testing.assert_close(reopened.local, point.local, atol=0, rtol=0)
    assert meta['iteration'] == 320
    updated = tmp_path / 'new.npz'
    checksum = save_checkpoint(updated, point, context=new, iteration=320, damping=1e-6,
                               objective=.1, details={'phase': 'restoration'})
    with pytest.raises(ValueError, match='context'):
        load_checkpoint(updated, **dict(args, expected_sha256=checksum, context=old))


def test_real_cuda_native_periocular_forward():
    keys = ('PERSONALAB_GNM_MODEL_FILE', 'PERSONALAB_PERIOCULAR_REFERENCE', 'PERSONALAB_PERIOCULAR_REFERENCE_SHA256')
    missing = [k for k in keys if k not in os.environ]
    if missing:
        pytest.skip('Required authenticated real inputs: ' + ', '.join(missing))
    assert torch.cuda.is_available(), "Real native qualification requires CUDA"
    from persona_lab.benchmark.model import load_benchmark_model
    from persona_lab.fitting.periocular_domain import PeriocularDomain
    model = load_benchmark_model(os.environ[keys[0]], dtype=torch.float64, device=torch.device('cuda'))
    config = SimpleNamespace(periocular_reference=os.environ[keys[1]],
                             periocular_reference_sha256=os.environ[keys[2]])
    domain = PeriocularDomain(model, config)
    assert model.reference.is_cuda and model.reference.dtype == DTYPE
    neutral = model.head().cpu().numpy()
    result = domain.contact.evaluate(neutral, exhaustive=True)
    assert len(domain.topology.skin) == 24820
    assert not result.defects, result.defects
    actual = domain.shapes['neutral']['left'].evaluate(domain.template, neutral, 'left')
    assert np.isfinite(actual.eigenvalues).all()
