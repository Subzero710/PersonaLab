"""Official-model phase 1 integration; requires the pinned GNM asset."""
from dataclasses import replace
import os
from time import perf_counter

import pytest
import torch

from persona_lab.benchmark.model import load_benchmark_model
from persona_lab.dense_reference import oracle_definition
from persona_lab.fitting.batched_jacobian import batch_jacobian
from persona_lab.fitting.configuration import LevenbergMarquardtConfig
from persona_lab.fitting.initialization import initialize
from persona_lab.fitting.levenberg_marquardt import StageCoordinates
from persona_lab.fitting.observations import prepare_observations
from persona_lab.fitting.parameters import FittingParameters, resolve_selection
from persona_lab.full_native_study import case_config, initialization, measurements, study_state


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_full_native_gnm_column_parity(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    model = load_benchmark_model(os.environ["PERSONALAB_GNM_MODEL_FILE"], dtype="float64", device=device)
    definition = oracle_definition(model, 96)
    truth = study_state(model, 42, 2)
    observations = measurements(model, definition, 42, truth)
    a = observations[0]
    validity = a.validity.clone()
    validity[4] = False
    weights = a.landmarks.new_ones(96)
    weights[7] = 0.3
    observations = (replace(a, validity=validity, weights=weights), observations[1])
    lm = LevenbergMarquardtConfig(fp64_square_root=True, jacobian_rows=32)
    config = case_config(model, "B", iterations=2, batch_size=2, lm=lm)
    selection = resolve_selection(model, config)
    assert selection.identity == tuple(model.head.identity_names)
    assert selection.expression == tuple(model.head.expression_names)
    assert not selection.fixed_identity and not selection.fixed_expression
    data = prepare_observations(observations, model.reference, config, model=model, correspondences=definition)
    geometry = data.surface.sparse_geometry(model)
    initial, _ = initialize(model, data, config, initialization("B", observations, truth), geometry=geometry)
    assert not initial.identity.count_nonzero() and not initial.expression.count_nonzero()
    aconfig = case_config(model, "A", iterations=2, batch_size=2, lm=lm)
    ainitial, _ = initialize(model, data, aconfig, initialization("A", observations, truth), geometry=geometry)
    torch.testing.assert_close(ainitial.expression, truth.expressions, rtol=0, atol=0)
    torch.testing.assert_close(ainitial.rotations, truth.rotations, rtol=0, atol=0)
    assert not ainitial.identity.count_nonzero()
    def evaluate(cfg, batches):
        params = FittingParameters(model, data, initial, selection, cfg, geometry=geometry)
        layout = StageCoordinates.from_parameters(params, ("identity", "expression", "pose"))
        position = layout.pack(params.values(), model.reference, len(data))
        start = perf_counter()
        results = [batch_jacobian(data, params, layout, position, begin, end) for begin, end in batches]
        if device == "cuda":
            torch.cuda.synchronize()
        print(f"columns={cfg.lm.jacobian_columns}, batches={batches}: {perf_counter()-start:.4f}s")
        return tuple(torch.cat(rows) for rows in zip(*results, strict=True))
    row_residual, row_jacobian = evaluate(config, [(0, 2)])
    column_config = replace(config, lm=replace(lm, jacobian_columns=24))
    column_residual, column_jacobian = evaluate(column_config, [(0, 2)])
    single_residual, single_jacobian = evaluate(column_config, [(0, 1), (1, 2)])
    assert row_jacobian.shape == column_jacobian.shape == (2, 192, 639)
    for residual, jacobian in ((column_residual, column_jacobian), (single_residual, single_jacobian)):
        torch.testing.assert_close(residual, row_residual, atol=1e-13, rtol=1e-10)
        torch.testing.assert_close(jacobian, row_jacobian, atol=2e-12, rtol=1e-9)
        assert not jacobian[0, 8:10].count_nonzero()
