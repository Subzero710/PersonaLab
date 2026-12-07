"""Explicit SQP feasibility restoration for the nonlinear periocular domain."""
from dataclasses import replace
import math
import os
from time import perf_counter

import torch

from .levenberg_marquardt import square_root_blocks
from .schur import BlockVector
from .restoration_lp import depth_guards, solve_restoration_lp, RestorationLPUnresolved
from .sqp import _dental_values, _exact_blocks, _is_feasible, _scales, dental_blocks


def _advance(position, step, fraction):
    return BlockVector(position.identity + fraction * step.identity, position.local + fraction * step.local)


def _keep_old_domain(blocks):
    # The dental feasibility convention is strict at the tolerance-expanded bound.
    guarded = [replace(row, slack=row.slack - torch.minimum(row.slack * 0.5,
                                    row.slack.new_full((), 1e-10))) for row in blocks[:4]]
    return guarded + blocks[4:]


@torch.no_grad()
def restore(model, data, parameters, layout, position, state, run, *, on_update=None):
    """Minimize the linearized worst violation with a GPU epigraph LP.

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
    trace = os.environ.get("PERSONALAB_PERIOCULAR_TRACE") == "1"

    def log(message):
        if trace:
            print(f"[periocular restoration {perf_counter()-before:.2f}s] {message}", flush=True)

    log(f"initial violation={state.violation:.9g}, cuts={len(state.cuts)}")

    def finish(status, reason):
        entry.update(status=status, reason=reason, seconds=perf_counter() - before,
                     final_violation=float(state.violation) if math.isfinite(state.violation) else None)
        log(f"{status}: {reason}; violation={state.violation:.9g}")
        return position, state, status, reason

    if state.feasible:
        return finish("feasible", "Initial state satisfies the nonlinear reference")
    linearized = None
    pending_cuts = {}
    seen = set(state.cuts)
    for iteration in range(config.periocular_restoration_iterations):
        if not math.isfinite(state.violation):
            return finish("local_geometry_failure", "Singular geometry or unresolved penetrating feature")
        log(f"iteration={iteration+1}: linearization, violation={state.violation:.9g}, cuts={len(state.cuts)}")
        with run.time("jacobian"):
            run.jacobian_evaluations += 1
            if linearized is None:
                system = square_root_blocks(data, parameters, layout, position, operations=run.operations)
                log("reprojection Jacobian complete")
                native = dental_blocks(dental.metrics, dental.linearize(parameters, layout, position))
                log("dental Jacobian complete")
                native += ocular.linearize(parameters, layout, position)
                log("ocular Jacobian complete")
                nonlinear = domain.linearize(parameters, layout, position, state.cuts)
                log("periocular Jacobian complete")
                linearized = system, native, nonlinear
            else:
                system, native, nonlinear = linearized
                nonlinear.extend(domain.linearize(parameters, layout, position, pending_cuts))
                log(f"reused unchanged Jacobians; added {len(pending_cuts)} contact cuts")
                pending_cuts.clear()
        log(f"iteration={iteration+1}: linearization complete")
        if not _is_feasible(native):
            return finish("old_domain_failure", "Restoration origin violates the existing dental or ocular domain")
        if not nonlinear:
            return finish("local_geometry_failure", "No differentiable inequality for the current violation")
        scales = _scales(system, native + nonlinear, options.diagonal_floor)
        guarded_native = _keep_old_domain(native)
        guards = depth_guards(nonlinear, state)
        log(f"iteration={iteration+1}: GPU epigraph solve; hard contact rows={sum(r.slack.numel() for r in guards)}")
        try:
            with run.time("linear_solve"):
                step, best, diagnostic = solve_restoration_lp(
                    guarded_native, nonlinear, guards, scales, log=log)
        except RestorationLPUnresolved as error:
            entry.setdefault("epigraph_solves", []).append({
                "iteration": iteration, "status": "unresolved", "error": str(error)})
            return finish("local_projection_failure", str(error))
        entry.setdefault("epigraph_solves", []).append({
            "iteration": iteration, "status": "verified_linear_direction", **diagnostic})
        log(f"iteration={iteration+1}: epigraph solve complete; target={best:.9g}")
        accepted = False
        for line in range(32):
            fraction = 2.0 ** -line
            log(f"iteration={iteration+1}: trial={line+1}/32 fraction={fraction:.9g}")
            candidate = _advance(position, step, fraction)
            proposed = layout.unpack(values, candidate)
            rows = dental.evaluate(parameters, proposed)
            exact = _exact_blocks(ocular, parameters, proposed, native, _dental_values(dental.metrics, rows))
            check = {"iteration": iteration, "fraction": fraction, "linearized_target": best,
                     "violation_before": float(state.violation), "accepted": False}
            entry["iterations"].append(check)
            if not _is_feasible(exact) or not ocular.report(parameters, proposed, full=True)["feasible"]:
                check["reason"] = "old_domain_violation"
                log("trial rejected: old_domain_violation")
                continue
            log("endpoint contact evaluation started")
            trial_state = domain.snapshot(parameters, proposed)
            log(f"endpoint contact evaluation complete; violation={trial_state.violation:.9g}")
            check["violation_after"] = float(trial_state.violation) if math.isfinite(trial_state.violation) else None
            if trial_state.violation >= state.violation:
                check["reason"] = "no_strict_violation_decrease"
                log("trial rejected: no_strict_violation_decrease")
                continue
            log("continuous contact certification started")
            swept = domain.swept(parameters, layout, position, candidate, state, trial_state, restoration=True)
            if not swept["feasible"]:
                check["reason"], check["swept"] = "contact_on_restoration_segment", swept
                log(f"trial rejected: continuous contact {swept.get('reason')}")
                if swept.get("reason") == "new_or_deeper_penetration_during_restoration":
                    pending_cuts = domain.restoration_endpoint_cuts(state, swept, seen)
                    if pending_cuts:
                        seen.update(pending_cuts)
                        check["new_restoration_cuts"] = len(pending_cuts)
                        log(f"reproject at unchanged origin with {len(pending_cuts)} new contact cuts")
                        break
                continue
            check["accepted"] = True
            check["reason"] = "feasible" if trial_state.feasible else "violation_decreased"
            log(f"trial accepted; violation={trial_state.violation:.9g}")
            position, state = candidate, trial_state
            layout.commit(parameters, position)
            if on_update is not None:
                on_update(position, state, iteration + 1, check)
            accepted = True
            linearized = None
            pending_cuts.clear()
            seen = set(state.cuts)
            break
        if not accepted and pending_cuts:
            continue
        if not accepted:
            return finish("local_line_search_failure", "No certified restoration step reduced the exact violation")
        if state.feasible:
            return finish("feasible", "Restored dental, ocular and periocular feasibility")
    return finish("restoration_budget_exhausted", "Restoration exhausted its iteration budget")
