"""Authenticated empirical dental geometry and feasible FP64 interior-point LM.

The inequality domain is operational, not a population-wide clinical certificate.
Only the logarithmic barrier parameter of the numerical algorithm is continued to
zero. The data objective itself has no anatomical penalty or coefficient prior.
"""

from dataclasses import replace
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np
import torch

# Relative numerical feasibility allowance, not a clinical margin. It covers
# conversion of native float32 asset buffers and FP64 evaluation of the same mesh.
FEASIBILITY_RTOL = 1e-6
CROWN_METRICS = (
    "diameter_mm", "area_mm2", "rms_radius_mm", "area_over_diameter_sq",
    "rms_radius_over_diameter", "major_variance_fraction", "middle_variance_fraction",
    "minor_variance_fraction",
)
PAIR_METRICS = ("centroid_distance_mm", "distance_over_mean_diameter")
FDI = {"upper": tuple(range(11, 19)) + tuple(range(21, 29)),
       "lower": tuple(range(31, 39)) + tuple(range(41, 49))}


def _require(condition, message):
    if not condition:
        raise ValueError(f"Dental envelope: {message}")


def _indices(value, size, name):
    _require(isinstance(value, list) and value and all(type(i) is int for i in value), name)
    arr = np.asarray(value, dtype=np.int64)
    _require(arr.min() >= 0 and arr.max() < size and len(np.unique(arr)) == len(arr), name)
    return arr


def _padded(rows):
    width = max(len(row) for row in rows)
    # Duplicate a real item in padding, then mask it. Degenerate padding
    # triangles must never enter the derivative of a zero cross-product norm.
    array = np.stack([np.concatenate((row, np.repeat(row[:1], width-len(row), axis=0))) for row in rows])
    mask = np.arange(width)[None, :] < np.asarray([len(row) for row in rows])[:, None]
    return array, mask


def _diameter(points):
    """Diameter of the vertex set. Select an actual maximizing pair, then AD it.

    This is also the diameter of the union of triangular surfaces. At ties the
    selected maximizing branch supplies a subgradient; no softmax approximation.
    Repeated padded vertices do not change the maximum.
    """
    with torch.no_grad():
        # Avoid the squared-norm/matrix-product cancellation of default cdist.
        distance = torch.cdist(points, points, compute_mode="donot_use_mm_for_euclid_dist")
        width = points.shape[-2]
        pair = distance.flatten(-2).argmax(-1)
        a, b = pair // width, pair % width
    def select(index):
        return points.gather(-2, index[..., None, None].expand(*index.shape, 1, 3)).squeeze(-2)
    return torch.linalg.vector_norm(select(a) - select(b), dim=-1)


class DentalMeasurements:
    """Exact reference metrics evaluated on the native compact dental vertex set."""

    def __init__(self, record, triangles, reference):
        _require(reference.dtype == torch.float64 and reference.shape == (17821, 3), "native FP64 GNM required")
        _require(triangles.shape == (35324, 3), "native topology dimensions")
        _require(record.get("schema_version") == 1 and record.get("kind") == "gnm_dental_operational_envelope",
                 "unsupported schema")
        _require(tuple(record.get(k) for k in ("vertex_count", "triangle_count", "index_origin", "geometry_unit",
                 "measurement_length_unit", "measurement_area_unit")) == (17821, 35324, 0, "m", "mm", "mm2"), "units or counts")
        _require(record.get("fdi_status") == "positional_not_independently_reviewed", "unexpected FDI provenance")
        _require(isinstance(record.get("crowns"), list) and len(record["crowns"]) == 32, "32 crowns required")
        crowns, all_faces, all_vertices = {}, set(), set()
        for row in record["crowns"]:
            jaw, fdi = row["jaw"], row["fdi"]
            _require(jaw in FDI and type(fdi) is int and fdi in FDI[jaw] and (jaw, fdi) not in crowns, "invalid FDI")
            v = _indices(row["vertices"], len(reference), "invalid crown vertex indices")
            f = _indices(row["triangles"], len(triangles), "invalid crown face indices")
            _require(np.array_equal(np.unique(triangles[f]), np.sort(v)) and row["smallest_vertex_index"] == int(v.min()),
                     "crown vertex/triangle mismatch")
            _require(not all_faces.intersection(f) and not all_vertices.intersection(v), "overlapping crowns")
            all_faces.update(f); all_vertices.update(v)
            crowns[jaw, fdi] = (v, triangles[f])
        self.native = np.array(sorted(all_vertices), dtype=np.int64)
        self.native_tensor = torch.as_tensor(self.native, device=reference.device)
        lookup = np.full(len(reference), -1, dtype=np.int64)
        lookup[self.native] = np.arange(len(self.native))
        order = tuple((jaw, fdi) for jaw, ids in FDI.items() for fdi in ids)
        _require(set(order) == set(crowns) and len(all_faces) == 3280, "incomplete native dental partition")
        vertex, _ = _padded([lookup[crowns[key][0]] for key in order])
        face, valid = _padded([lookup[crowns[key][1]] for key in order])
        self.vertex = torch.as_tensor(vertex, device=reference.device)
        self.face = torch.as_tensor(face, device=reference.device)
        self.valid = torch.as_tensor(valid, device=reference.device)
        pair_keys = [(jaw, a, b) for jaw, ids in FDI.items() for a, b in combinations(ids, 2)]
        pair_indices = [(order.index((jaw, a)), order.index((jaw, b))) for jaw, a, b in pair_keys]
        self.pair = torch.as_tensor(pair_indices, dtype=torch.long, device=reference.device)
        self.arches = tuple(torch.as_tensor(lookup[np.unique(np.concatenate([crowns[jaw, fdi][0] for fdi in ids]))],
                                           device=reference.device) for jaw, ids in FDI.items())
        keys = ([('crown', jaw, str(fdi), metric) for jaw, fdi in order for metric in CROWN_METRICS]
                + [('pair', jaw, f'{a}-{b}', metric) for jaw, a, b in pair_keys for metric in PAIR_METRICS]
                + [('arch', jaw, 'all', 'diameter_mm') for jaw in FDI])
        rows = record.get("bounds")
        _require(isinstance(rows, list) and len(rows) == len(keys) == 738, "738 bounds required")
        def key(row):
            return tuple(row[k] for k in ("region", "jaw", "fdi_or_pair", "metric"))
        by_key = {key(row): row for row in rows}
        _require(len(by_key) == len(keys) and set(by_key) == set(keys), "missing or duplicate metric")
        self.keys = tuple(keys)
        lower, upper, template = [], [], []
        for k in keys:
            row = by_key[k]
            lo, hi, t, hmin, hmax = (row[name] for name in ("lower", "upper", "template", "human_min", "human_max"))
            _require(all(type(x) in (float, int) and math.isfinite(x) for x in (lo, hi, t, hmin, hmax))
                     and 0 < lo < hi and lo <= t <= hi and 0 < hmin <= hmax
                     and lo == min(t, hmin) and hi == max(t, hmax)
                     and type(row["human_n"]) is int and row["human_n"] > 0, f"invalid bounds for {k}")
            lower.append(lo); upper.append(hi); template.append(t)
        self.lower, self.upper = reference.new_tensor(lower), reference.new_tensor(upper)
        self.scale = torch.maximum(self.lower.abs(), self.upper.abs())
        with torch.no_grad():
            got = self(reference[self.native_tensor][None])[0]
            expected = reference.new_tensor(template)
            _require(bool(((got - expected).abs() <= self.scale * FEASIBILITY_RTOL).all()),
                     "native template does not reproduce reference metrics")

    def __call__(self, vertices):
        # Input is (..., compact_vertices, 3) in metres; geometry in mm below.
        if vertices.dtype != torch.float64 or vertices.shape[-2:] != (len(self.native), 3):
            raise ValueError("Dental measurements require compact native FP64 vertices")
        v = vertices * 1000
        diameter = _diameter(v[..., self.vertex, :])
        x = v[..., self.face, :]
        origin = x[..., 0, 0, :]
        x = x - origin[..., None, None, :]
        cross = torch.linalg.cross(x[..., 1, :] - x[..., 0, :], x[..., 2, :] - x[..., 0, :], dim=-1)
        weights = torch.linalg.vector_norm(cross, dim=-1) * 0.5
        weights = weights * self.valid
        area = weights.sum(-1)
        if not bool(torch.isfinite(v).all() & (area > 0).all() & (diameter > 0).all()):
            raise ValueError("Invalid dental surface area or diameter")
        centroid = (weights[..., None] * x.mean(-2)).sum(-2) / area[..., None]
        x = x - centroid[..., None, None, :]
        s = x.sum(-2)
        cov = ((x.mT @ x + s[..., :, None] * s[..., None, :]) * weights[..., None, None]).sum(-3)
        cov = cov / (12 * area[..., None, None])
        eig = torch.linalg.eigvalsh(cov).flip(-1)
        total = eig.sum(-1)
        if not bool(torch.isfinite(eig).all() & (eig >= 0).all() & (total > 0).all()):
            raise ValueError("Invalid dental surface covariance")
        rms = total.sqrt()
        fractions = eig / total[..., None]
        crown = torch.cat((torch.stack((diameter, area, rms, area / diameter.square(), rms / diameter), -1), fractions), -1)
        center = centroid + origin
        a, b = self.pair.unbind(-1)
        dist = torch.linalg.vector_norm(center[..., a, :] - center[..., b, :], dim=-1)
        pair = torch.stack((dist, dist / ((diameter[..., a] + diameter[..., b]) / 2)), -1)
        arch = torch.stack([_diameter(v[..., ids, :]) for ids in self.arches], -1)
        return torch.cat((crown.flatten(-2), pair.flatten(-2), arch), -1)

    def slacks(self, normalized):
        """Strictly positive slacks in numerical-tolerance-expanded intervals."""
        return (normalized - self.lower / self.scale + FEASIBILITY_RTOL,
                self.upper / self.scale - normalized + FEASIBILITY_RTOL)

    def report(self, normalized):
        violation = torch.maximum(self.lower / self.scale - normalized, normalized - self.upper / self.scale).clamp_min(0)
        lo, hi = self.slacks(normalized)
        finite = bool(torch.isfinite(normalized).all())
        return {"feasible": finite and bool((lo > 0).all() & (hi > 0).all()),
                "max_relative_violation": float(violation.max()) if finite else None,
                "violations_beyond_numerical_tolerance": int((violation >= FEASIBILITY_RTOL).sum()) if finite else None,
                "near_active_bounds": int(((lo <= 2 * FEASIBILITY_RTOL) | (hi <= 2 * FEASIBILITY_RTOL)).sum()) if finite else None,
                "minimum_normalized_slack": float(torch.minimum(lo, hi).min()) if finite else None}


class DentalConstraints:
    def __init__(self, model, config):
        from ..gnm_geometry import SparseHeadLandmarks
        raw = Path(config.dental_envelope).read_bytes()
        digest = sha256(raw).hexdigest()
        _require(digest == config.dental_envelope_sha256, "reference SHA-256 mismatch")
        record = json.loads(raw)
        for key in ("asset_sha256", "topology_sha256", "vertex_count", "triangle_count"):
            _require(record.get(key) == model.metadata[key], f"model {key} mismatch")
        self.metrics = DentalMeasurements(record, model.triangles, model.reference)
        idx = self.metrics.native[:, None]
        self.geometry = SparseHeadLandmarks(model.head, indices=idx, weights=np.ones_like(idx, dtype=np.float64))
        self.head = model.head
        self.digest = digest
        self.provenance = record["source_sha256"]
        self.fdi_status = record["fdi_status"]

    def neutral(self, identity):
        ref = self.head.template_vertex_positions
        v = self.geometry(identity, ref.new_zeros((1, self.head.expression_dim)),
                          ref.new_zeros((1, self.head.num_joints, 3)), ref.new_zeros((1, 3)))
        return self.metrics(v)[0] / self.metrics.scale

    def posed(self, parameters, values, start, stop):
        args = parameters.geometry(start, stop, values, batched_identity=True)
        return self.metrics(self.geometry(*args)) / self.metrics.scale

    @torch.no_grad()
    def feasible_poses(self, identity, expression, rotations, translation, batch_size):
        """Apply the same inequality domain during pose-grid initialization."""
        masks = []
        for batch in rotations.split(batch_size):
            v = self.geometry(identity, expression.expand(len(batch), -1), batch,
                              translation.expand(len(batch), -1))
            rows = self.metrics(v) / self.metrics.scale
            lo, hi = self.metrics.slacks(rows)
            masks.append(torch.isfinite(rows).all(-1) & (lo > 0).all(-1) & (hi > 0).all(-1))
        return torch.cat(masks)

    @torch.no_grad()
    def evaluate(self, parameters, values):
        n = len(parameters.observation_ids)
        identity = parameters.geometry(0, 1, values.batch(0, 1))[0]
        rows = [self.neutral(identity)[None]]
        for start in range(0, n, parameters.config.batch_size):
            stop = min(n, start + parameters.config.batch_size)
            rows.append(self.posed(parameters, values.batch(start, stop), start, stop))
        return torch.cat(rows)

    @torch.no_grad()
    def evaluate_full(self, parameters, values):
        """Independent full GNM forward for the initial and exported state."""
        ref = self.head.template_vertex_positions
        identity = parameters.geometry(0, 1, values.batch(0, 1))[0]
        neutral = self.head(identity, ref.new_zeros(self.head.expression_dim),
                            ref.new_zeros((self.head.num_joints, 3)), ref.new_zeros(3))
        rows = [self.metrics(neutral[self.metrics.native_tensor][None]) / self.metrics.scale]
        for start in range(0, len(parameters.observation_ids), parameters.config.batch_size):
            stop = min(len(parameters.observation_ids), start + parameters.config.batch_size)
            args = parameters.geometry(start, stop, values.batch(start, stop), batched_identity=True)
            mesh = self.head(*args)
            rows.append(self.metrics(mesh[:, self.metrics.native_tensor]) / self.metrics.scale)
        return torch.cat(rows)

    def _detailed_row(self, row):
        metrics = self.metrics
        report = metrics.report(row)
        lo, hi = metrics.slacks(row)
        value = (row * metrics.scale).tolist()
        active = (torch.minimum(lo, hi) <= 2 * FEASIBILITY_RTOL).nonzero().flatten().tolist()
        report["active_or_violated_metrics"] = [dict(zip(("region", "jaw", "fdi_or_pair", "metric"), metrics.keys[i])) | {
            "value": value[i], "lower": float(metrics.lower[i]), "upper": float(metrics.upper[i]),
            "side": "lower" if float(lo[i]) <= float(hi[i]) else "upper"} for i in active]
        report["diameters_mm"] = {f"{region}:{jaw}:{identifier}": value[i]
            for i, (region, jaw, identifier, metric) in enumerate(metrics.keys) if metric == "diameter_mm"}
        return report

    @torch.no_grad()
    def report(self, parameters, values):
        sparse = self.evaluate(parameters, values)
        rows = self.evaluate_full(parameters, values)
        if not bool(((rows - sparse).abs() <= FEASIBILITY_RTOL).all()):
            raise ValueError("Full and compact GNM dental metrics disagree beyond numerical tolerance")
        return {"all": self.metrics.report(rows), "compact": self.metrics.report(sparse),
                "full_compact_max_relative_difference": float((rows - sparse).abs().max()),
                "neutral": self._detailed_row(rows[0]),
                "posed": {key: self._detailed_row(row) for key, row in zip(parameters.observation_ids, rows[1:], strict=True)}}

    @torch.enable_grad()
    def linearize(self, parameters, layout, position):
        from .jacobian_columns import independent_column_jacobian
        from .schur import BlockVector
        p, q = position.identity.numel(), position.local.shape[1]
        n = len(parameters.observation_ids)
        base = parameters.values()
        batch = parameters.config.lm.jacobian_columns or parameters.config.lm.jacobian_rows
        # Neutral constraints belong to the shared identity block only.
        point = position.identity.detach().requires_grad_()
        identity = parameters.geometry(0, 1, layout.unpack(base.batch(0, 1), BlockVector(point, position.local[:1])))[0]
        neutral = self.neutral(identity)
        neutral_jac = independent_column_jacobian(neutral, point, batch) if layout.identity else neutral.new_zeros((len(neutral), p))
        rows, jac = [], []
        for start in range(0, n, parameters.config.batch_size):
            stop = min(n, start + parameters.config.batch_size)
            count = stop - start
            point = torch.cat((position.identity.expand(count, -1), position.local[start:stop]), -1).detach().requires_grad_()
            vals = replace(base.batch(start, stop), **{
                name: point[:, :p][:, col] for name, col in layout.shared_columns()}, **{
                name: point[:, p:][:, col] for name, col in layout.columns()})
            row = self.posed(parameters, vals, start, stop)
            rows.append(row.detach())
            jac.append(independent_column_jacobian(row, point, batch))
        return neutral.detach(), neutral_jac, torch.cat(rows), torch.cat(jac)


def barrier_rows(slacks, jacobian, mu):
    """PSD Gauss-Newton model of -mu sum(log(s)), one row per interval.

    Gradient = mu (1/s_upper - 1/s_lower) J; curvature in measurement
    coordinates = mu (1/s_upper^2 + 1/s_lower^2). The Lagrangian geometry
    curvature is not approximated by a population regularizer.
    """
    lo, hi = slacks
    if not bool((lo > 0).all() & (hi > 0).all()):
        raise ValueError("Dental interior-point iterate is not strictly feasible")
    root = math.sqrt(mu)
    # hypot prevents avoidable overflow in the squared reciprocal sum.
    a, b = lo.reciprocal(), hi.reciprocal()
    length = torch.hypot(a, b)
    slope = root * length
    residual = root * ((b - a) / length)
    return residual, jacobian * slope[..., None]


def _merit(metrics, rows, data_loss, mu):
    lo, hi = metrics.slacks(rows)
    if not bool(torch.isfinite(rows).all() & (lo > 0).all() & (hi > 0).all()):
        return None
    value = data_loss - 2 * mu * float(lo.log().sum() + hi.log().sum())
    return value if math.isfinite(value) else None


def _barrier_system(system, constraints, linear, mu):
    from .square_root import SquareRootBlocks, compress_observation_rows
    neutral, jn, posed, jp = linear
    rn, an = barrier_rows(constraints.metrics.slacks(neutral), jn, mu)
    rp, ap = barrier_rows(constraints.metrics.slacks(posed), jp, mu)
    n, _, p = system.shared.shape
    q = system.local.shape[-1]
    # Neutral rows must occur exactly once. Compress their shared Jacobian and
    # pad the reduced rows with zeros for other views, without dense joint matrices.
    rn, an = compress_observation_rows(an, rn)
    shared = system.shared.new_zeros((n, len(rn), p))
    local = system.local.new_zeros((n, len(rn), q))
    residual = system.residual.new_zeros((n, len(rn)))
    shared[0], residual[0] = an, rn
    all_j = torch.cat((torch.cat((system.shared, system.local), -1), ap,
                       torch.cat((shared, local), -1)), dim=1)
    all_r = torch.cat((system.residual, rp, residual), dim=1)
    if not bool(torch.isfinite(all_j).all() & torch.isfinite(all_r).all()):
        raise FloatingPointError("Nonfinite dental barrier linearization")
    all_r, all_j = compress_observation_rows(all_j, all_r)
    return SquareRootBlocks.create(all_j, all_r, p, system.batch_size)


def _kkt_scales(system, linear, floor):
    from .schur import BlockVector, _scale
    _, jn, _, jp = linear
    p = system.shared.shape[-1]
    a = system.shared.square().sum((0, 1)) + jn.square().sum(0) + jp[..., :p].square().sum((0, 1))
    b = system.local.square().sum(1) + jp[..., p:].square().sum(1)
    return BlockVector(_scale(a, floor), _scale(b, floor))


@torch.no_grad()
def fit_constrained_stage(model, data, parameters, stage, groups, values, stats, run, record):
    """Feasible nonlinear interior-point Gauss-Newton with block square-root LM.

    Every accepted candidate is tested on exact neutral and posed metrics.
    Barrier centering and continuation solve the inequalities; a step is not
    merely rejected when it first crosses a bound. Backtracking enforces both
    nonlinear feasibility and merit descent. No unconstrained fallback.
    """
    from .levenberg_marquardt import StageCoordinates, square_root_blocks, _candidate, _effective_step, _step_norms
    from .monitoring import OptimizationUpdate, Trial, Linearization, finite_norm
    from .schur import BlockVector
    from .square_root import square_root_step
    config, options, constraints = parameters.config, parameters.config.lm, parameters.dental
    layout = StageCoordinates.from_parameters(parameters, groups)
    base = parameters.values()
    position = layout.pack(base, model.reference, len(data))
    current = constraints.evaluate(parameters, layout.unpack(base, position))
    if not constraints.metrics.report(current)["feasible"]:
        raise ValueError("Dental-constrained stage requires a feasible initial state")
    count = 2 * current.numel()
    gap_target = config.dental_duality_gap_tolerance
    mu = max(values.total / (2 * count), gap_target / (2 * count))
    damping = options.initial_damping
    run.stage_damping = damping
    fixed = torch.zeros_like(position.local, dtype=torch.bool)
    trace = run.dental_trace
    for index in range(stage.iterations):
        run.jacobian_evaluations += 1
        with run.time("jacobian"):
            system = square_root_blocks(data, parameters, layout, position, operations=run.operations)
            linear = constraints.linearize(parameters, layout, position)
            current = torch.cat((linear[0][None], linear[2]))
            kkt_scales = _kkt_scales(system, linear, options.diagonal_floor)
        # Recenter for decreasing mu, without recomputing the data Jacobian.
        while True:
            with run.time("linear_solve"):
                augmented = _barrier_system(system, constraints, linear, mu)
                stationarity = finite_norm(2 * augmented.gradient.identity * kkt_scales.identity,
                                           2 * augmented.gradient.local * kkt_scales.local)
                native = finite_norm(2 * augmented.gradient.identity, 2 * augmented.gradient.local)
            gap = 2 * mu * count
            ready = stationarity <= options.scaled_gradient_tolerance and (
                config.gradient_tolerance is None or native <= config.gradient_tolerance)
            if gap <= gap_target or stationarity > max(options.scaled_gradient_tolerance, 0.1 * gap):
                break
            next_mu = max(mu * 0.2, gap_target / (2 * count) * 0.99)
            if next_mu >= mu:
                break
            mu = next_mu
        feasibility = constraints.metrics.report(current)
        if not feasibility["feasible"]:
            raise ValueError("Dental metrics lost feasibility at committed state")
        trace["linearizations"].append({"stage": stage.name, "iteration": index, "accepted_updates": len(run.updates),
              "barrier_mu": mu, "duality_gap": gap, "scaled_kkt_stationarity": stationarity,
              "native_kkt_stationarity": native, **feasibility})
        run.linearizations.append(Linearization(stage.name, index, values.total, damping, native,
              stationarity, 0, None, None))
        if index == 0 or len(run.updates) % config.log_every == 0:
            record(stage.name, index, values, stats, {"dental_kkt_scaled": stationarity, "dental_duality_gap": gap})
        if ready and gap <= gap_target:
            return values, stats, "converged", "dental-constrained KKT and duality-gap tolerances reached"
        merit = _merit(constraints.metrics, current, values.total, mu)
        if merit is None:
            raise FloatingPointError("Invalid committed dental barrier merit")
        scales = augmented.scales(options.diagonal_floor)
        accepted = False
        trial_number = 0
        for trial in range(1, options.max_trials + 1):
            with run.time("linear_solve"):
                step, _ = square_root_step(augmented, scales, damping, fixed, operations=run.operations)
            reason = "dental_line_search_exhausted"
            # Bound the fraction of the linearized distance to the boundary.
            dn = linear[1] @ step.identity
            dp = linear[3][..., :position.identity.numel()] @ step.identity + (
                linear[3][..., position.identity.numel():] @ step.local.unsqueeze(-1)).squeeze(-1)
            motion = torch.cat((dn[None], dp))
            lo, hi = constraints.metrics.slacks(current)
            # Only decreasing slacks restrict the step. The 0.995 factor is an
            # algorithmic fraction-to-boundary, not a change to the domain.
            inf = torch.full_like(motion, float("inf"))
            alpha = min(1., 0.995 * float(torch.minimum(torch.where(motion < 0, lo / -motion, inf),
                                             torch.where(motion > 0, hi / motion, inf)).min()))
            for _ in range(32):
                predicted = actual = ratio = norm = scaled = None
                try:
                    point = _candidate(position, BlockVector(step.identity * alpha, step.local * alpha), None, None)
                    effective = _effective_step(position, point)
                    norm, scaled = _step_norms(effective, scales)
                    predicted = augmented.predicted_reduction(effective)
                    if not math.isfinite(predicted) or predicted <= 0:
                        reason = "nonpositive_barrier_model_reduction"
                    else:
                        proposed = layout.unpack(base, point)
                        candidate_rows = constraints.evaluate(parameters, proposed)
                        candidate_merit = _merit(constraints.metrics, candidate_rows, 0., mu)
                        if candidate_merit is None:
                            reason = "infeasible_dental_trial"
                        else:
                            trial_values, trial_stats = run.evaluate(model, data, parameters, candidate=proposed, least_squares=True)
                            actual = merit - (candidate_merit + trial_values.total)
                            ratio = actual / predicted
                            if math.isfinite(ratio) and actual > 0 and ratio >= options.acceptance_threshold:
                                accepted = True
                                reason = "accepted_dental_feasible"
                            else:
                                reason = "insufficient_barrier_reduction"
                except (ValueError, FloatingPointError) as error:
                    reason = f"invalid_dental_trial: {error}"
                trial_number += 1
                def finite_or_none(value):
                    return value if value is not None and math.isfinite(value) else None
                run.add_trial(Trial(stage.name, index, trial_number, damping, accepted, reason, stationarity,
                                    norm, finite_or_none(predicted), finite_or_none(actual), finite_or_none(ratio),
                                    {"barrier_mu": mu, "step_fraction": alpha, "damping_trial": trial}, scaled,
                                    step_kind="dental_interior_point"))
                if accepted:
                    position, values, stats, current = point, trial_values, trial_stats, candidate_rows
                    layout.commit(parameters, point)
                    run.last_objective, run.accepted_stats = values, stats
                    run.updates.append(OptimizationUpdate(stage.name, index + 1, norm, scaled, parameters.focal_factors()))
                    trace["accepted"].append({"stage": stage.name, "iteration": index + 1,
                        "accepted_updates": len(run.updates), "objective": values.total,
                        **constraints.metrics.report(current)})
                    if ratio > 0.75:
                        damping = max(options.minimum_damping, damping / 3)
                    elif ratio < 0.25:
                        damping = min(options.maximum_damping, damping * 4)
                    run.stage_damping = damping
                    run.trace_accepted_state(parameters, len(data), values)
                    break
                alpha *= 0.5
            if accepted:
                break
            if damping >= options.maximum_damping:
                break
            damping = min(options.maximum_damping, damping * 4)
            run.stage_damping = damping
        if not accepted:
            return values, stats, "no_acceptable_step", f"dental-constrained line search failed ({reason})"
    return values, stats, "budget_exhausted", "dental-constrained iteration budget reached (feasibility maintained, stationarity not certified)"
