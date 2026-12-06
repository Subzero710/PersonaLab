"""Explicit SQP feasibility restoration for the nonlinear periocular domain."""
from dataclasses import replace
import math
from time import perf_counter

import torch

from .levenberg_marquardt import square_root_blocks
from .schur import BlockVector
from .sqp import BlockQR, _dental_values, _exact_blocks, _is_feasible, _project_correction, _scales, dental_blocks


def _advance(position, step, fraction):
    return BlockVector(position.identity + fraction * step.identity, position.local + fraction * step.local)


def _keep_old_domain(blocks):
    # The dental feasibility convention is strict at the tolerance-expanded bound.
    guarded = [replace(row, slack=row.slack - torch.minimum(row.slack * 0.5,
                                    row.slack.new_full((), 1e-10))) for row in blocks[:4]]
    return guarded + blocks[4:]


@torch.no_grad()
def restore(model, data, parameters, layout, position, state, run, *, on_update=None):
    """Minimize the exact worst violation using constrained QR projections.

    A target violation is a restoration merit bound, expressed in the exact
    inequality coordinates. Reprojection fitting starts only at zero debt.
    A failed projection or lack of local progress is reported as a local result.
    """
    before = perf_counter()
    domain, dental, ocular = parameters.periocular, parameters.dental, parameters.ocular
    config, options = parameters.config, parameters.config.lm
    entry = {"initial_violation": float(state.violation) if math.isfinite(state.violation) else None,
             "iterations": [], "status": "in_progress"}
    run.dental_trace["periocular_restoration"] = entry
    values = parameters.values()

    def finish(status, reason):
        entry.update(status=status, reason=reason, seconds=perf_counter() - before,
                     final_violation=float(state.violation) if math.isfinite(state.violation) else None)
        return position, state, status, reason

    if state.feasible:
        return finish("feasible", "Initial state satisfies the nonlinear reference")
    for iteration in range(config.periocular_restoration_iterations):
        if not math.isfinite(state.violation):
            return finish("local_geometry_failure", "Singular geometry or unresolved penetrating feature")
        with run.time("jacobian"):
            run.jacobian_evaluations += 1
            system = square_root_blocks(data, parameters, layout, position, operations=run.operations)
            native = dental_blocks(dental.metrics, dental.linearize(parameters, layout, position))
            native += ocular.linearize(parameters, layout, position)
            nonlinear = domain.linearize(parameters, layout, position, state.cuts)
        if not _is_feasible(native):
            return finish("old_domain_failure", "Restoration origin violates the existing dental or ocular domain")
        if not nonlinear:
            return finish("local_geometry_failure", "No differentiable inequality for the current violation")
        scales = _scales(system, native + nonlinear, options.diagonal_floor)
        factor = BlockQR(system, scales, options.initial_damping)
        # Numerical search over the linearized worst-violation epigraph.
        # The zero-step bound is known. Every projection keeps the old domain.
        best = lower = 0.
        upper = max(state.violation, *(-float(row.slack.min()) for row in nonlinear))
        correction = None
        errors = []
        for attempt in range(16):
            target = 0. if attempt == 0 else (lower + upper) * 0.5
            new_bounds = [replace(row, slack=row.slack + target) for row in nonlinear]
            try:
                trial = _project_correction(factor, _keep_old_domain(native) + new_bounds)
            except FloatingPointError as error:
                lower = target
                errors.append(str(error))
            else:
                correction, best, upper = trial, target, target
                if target == 0.:
                    break
        if correction is None or float(correction.norm()) == 0.:
            entry["iterations"].append({"iteration": iteration, "projection_errors": errors})
            return finish("local_projection_failure", "Linearized restoration found no improving feasible direction")
        step = factor.step(correction)
        accepted = False
        for line in range(32):
            fraction = 2.0 ** -line
            candidate = _advance(position, step, fraction)
            proposed = layout.unpack(values, candidate)
            rows = dental.evaluate(parameters, proposed)
            exact = _exact_blocks(ocular, parameters, proposed, native, _dental_values(dental.metrics, rows))
            check = {"iteration": iteration, "fraction": fraction, "linearized_target": best,
                     "violation_before": float(state.violation), "accepted": False}
            entry["iterations"].append(check)
            if not _is_feasible(exact) or not ocular.report(parameters, proposed, full=True)["feasible"]:
                check["reason"] = "old_domain_violation"
                continue
            trial_state = domain.snapshot(parameters, proposed)
            check["violation_after"] = float(trial_state.violation) if math.isfinite(trial_state.violation) else None
            if trial_state.violation >= state.violation:
                check["reason"] = "no_strict_violation_decrease"
                continue
            swept = domain.swept(parameters, layout, position, candidate, state, trial_state, restoration=True)
            if not swept["feasible"]:
                check["reason"], check["swept"] = "contact_on_restoration_segment", swept
                continue
            check["accepted"] = True
            check["reason"] = "feasible" if trial_state.feasible else "violation_decreased"
            position, state = candidate, trial_state
            layout.commit(parameters, position)
            if on_update is not None:
                on_update(position, state, iteration + 1, check)
            accepted = True
            break
        if not accepted:
            return finish("local_line_search_failure", "No certified restoration step reduced the exact violation")
        if state.feasible:
            return finish("feasible", "Restored dental, ocular and periocular feasibility")
    return finish("restoration_budget_exhausted", "Restoration exhausted its iteration budget")
