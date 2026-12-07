"""Native SQP rows for strict contact or reviewed empirical periocular constraints."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch

from ..gnm_geometry import SparseHeadLandmarks
from ..periocular.contact import ContactDomain, swept_contacts
from ..periocular.geometry import SIDES, gram, mesh_scale, native_topology, numerical_length
from ..periocular.reference import load_reference
from ..periocular.shape import ShapeDomain
from .dental_boundary_rows import _row_block, _vjp_rows
from .contact_rows import contact_values
from .schur import BlockVector


@dataclass
class Snapshot:
    meshes: dict
    shapes: dict
    contacts: dict
    violation: float
    cuts: dict

    @property
    def feasible(self):
        return self.violation == 0.


class PeriocularDomain:
    def __init__(self, model, config):
        ref = model.reference
        if ref.dtype != torch.float64 or ref.device.type != "cuda":
            raise ValueError("Nonlinear periocular fitting requires the native FP64 CUDA asset")
        self.head, self.ref = model.head, ref
        self.template = ref.detach().cpu().numpy()
        self.length = mesh_scale(self.template)
        self.topology = native_topology(model.triangles, self.head.vertex_groups.detach().cpu().numpy(),
                                        tuple(self.head.vertex_group_names))
        self.digest = config.periocular_reference_sha256
        self.contact_only = getattr(config, "periocular_contact_only", False)
        if type(self.contact_only) is not bool:
            raise ValueError("periocular_contact_only must be boolean")
        if self.contact_only:
            if config.periocular_reference is not None or self.digest is not None:
                raise ValueError("Strict contact cannot consume an empirical reference")
            # No exception, artificial shape envelope, or implicit fallback.
            self.shapes = None
            self.contact = ContactDomain(self.topology, {
                side: {"crossings": [], "interior": []} for side in SIDES
            }, cuda_device=ref.device)
        else:
            record = load_reference(config.periocular_reference, self.digest, self.topology,
                                    model.metadata["asset_sha256"], model.metadata["topology_sha256"])
            self.shapes = {phase: {side: ShapeDomain(self.topology, bounds[phase])
                                  for side, bounds in record["bounds"].items()} for phase in ("neutral", "posed")}
            self.contact = ContactDomain(self.topology, record["contact"]["by_side"], cuda_device=ref.device)
        self.joint_names = tuple(self.head.joint_names)
        regressor = self.head.pose_correctives_regressor
        self.corrective_norms = None if regressor is None else (
            regressor.reshape(len(self.joint_names), 9, self.head.num_vertices, 3).norm(dim=-1).sum(dim=1))

    def _coords(self, parameters, values, obs):
        if obs is None:
            alpha = parameters.geometry(0, 1, values.batch(0, 1))[0]
            r = self.ref
            return (alpha[None], r.new_zeros((1, self.head.expression_dim)),
                    r.new_zeros((1, self.head.num_joints, 3)), r.new_zeros((1, 3)))
        return parameters.geometry(obs, obs + 1, values.batch(obs, obs + 1), batched_identity=True)

    @torch.no_grad()
    def mesh_tensors(self, parameters, values):
        result = {None: self.head(*self._coords(parameters, values, None))[0]}
        count = len(parameters.observation_ids)
        for start in range(0, count, parameters.config.batch_size):
            stop = min(start + parameters.config.batch_size, count)
            native = parameters.geometry(start, stop, values.batch(start, stop), batched_identity=True)
            result.update(zip(range(start, stop), self.head(*native), strict=True))
        return result

    @torch.no_grad()
    def meshes(self, parameters, values):
        return {obs: mesh.cpu().numpy() for obs, mesh in self.mesh_tensors(parameters, values).items()}

    @torch.no_grad()
    def snapshot(self, parameters, values, *, exhaustive=False):
        tensors = self.mesh_tensors(parameters, values)
        # Exact IPC still needs host vertices. Reuse the original CUDA mesh
        # for the batched spatial operations instead of re-uploading it.
        meshes = {obs: mesh.cpu().numpy() for obs, mesh in tensors.items()}
        contacts, shapes, cuts = {}, {}, {}
        violation = 0.
        for obs, mesh in meshes.items():
            phase = "neutral" if obs is None else "posed"
            reference = self.template if obs is None else meshes[None]
            shapes[obs] = {}
            contacts[obs] = contact = self.contact.evaluate(mesh, exhaustive=exhaustive, gpu_mesh=tensors[obs])
            guard = numerical_length(mesh)
            if contact.defects:
                violation = np.inf
            contact_violation = 0.
            for key, witness in sorted(contact.witnesses.items()):
                margin = witness.margin(mesh)
                # Tangency classification is independent of working row selection.
                if margin <= guard:
                    cuts[(obs, "contact", *key)] = witness
                if margin < -guard:
                    contact_violation = max(contact_violation, -margin / self.length)
            if not contact.feasible and contact_violation == 0:
                contact_violation = np.inf  # An exact violation with no differentiable witness.
            violation = max(violation, contact_violation)
            if self.contact_only:
                continue
            for side in SIDES:
                domain = self.shapes[phase][side]
                shape = shapes[obs][side] = domain.evaluate(reference, mesh, side)
                violation = max(violation, shape.violation)
                for cut in shape.cuts:
                    cuts[self.shape_key(obs, cut)] = cut
        return Snapshot(meshes, shapes, contacts, violation, cuts)

    def shape_key(self, obs, cut):
        patch = self.topology.patches[cut.side]
        native = tuple(patch.hinge_vertices[cut.row, :2].tolist()) if cut.family == "curvature" else (int(patch.faces[cut.row]),)
        return (obs, cut.family, cut.side, *native, tuple(np.round(cut.direction, 13)))

    def report(self, snapshot, ids):
        states = {}
        for obs, shapes in snapshot.shapes.items():
            state_id = "neutral" if obs is None else ids[obs]
            shape = ({side: {"status": "not_enforced_no_empirical_reference"} for side in SIDES}
                     if self.contact_only else {side: state.report for side, state in shapes.items()})
            states[state_id] = {"shape": shape, "contact": snapshot.contacts[obs].report()}
        return {"source_sha256": self.digest,
                "mode": "strict_contact" if self.contact_only else "empirical_reference",
                "contact_execution": {"spatial": "cuda_float64",
                                      "winding_and_nearest": "cuda_float64",
                                      "contact_witnesses_and_predicates": "cpu_float64",
                                      "nonlinear_ccd": "cpu_float64"},
                "shape_bounds_enforced": not self.contact_only,
                "feasible": snapshot.feasible,
                "max_violation": float(snapshot.violation) if np.isfinite(snapshot.violation) else None,
                "states": states}

    def _geometry_function(self, parameters, layout, position, obs, compact=None, *, posed_only=False):
        base, p = parameters.values(), position.identity.numel()
        coords = position.identity if obs is None else torch.cat((position.identity, position.local[obs]))
        native = self.head if compact is None else compact

        def mesh(z):
            first = 0 if obs is None else obs
            local = position.local[:1] if obs is None else z[None, p:]
            values = layout.unpack(base.batch(first, first + 1), BlockVector(z[:p], local))
            if posed_only and obs is not None:
                return native(*parameters.geometry(obs, obs + 1, values, batched_identity=True))[0]
            identity = parameters.geometry(first, first+1, values)[0]
            r = self.ref
            neutral = native(identity[None], r.new_zeros((1, self.head.expression_dim)),
                             r.new_zeros((1, self.head.num_joints, 3)), r.new_zeros((1, 3)))[0]
            if obs is None:
                return neutral
            return neutral, native(*parameters.geometry(obs, obs + 1, values, batched_identity=True))[0]

        return coords.detach(), mesh

    @torch.enable_grad()
    def linearize(self, parameters, layout, position, cuts):
        result, p = [], position.identity.numel()
        grouped = {}
        for key, cut in cuts.items():
            grouped.setdefault(key[:3], []).append((key, cut))
        for (obs, family, side), rows in grouped.items():
            phase = "neutral" if obs is None else "posed"
            if family != "contact" and self.contact_only:
                raise ValueError("Shape inequality in strict contact mode")
            shape = None if family == "contact" else self.shapes[phase][side]
            items = [cut for _, cut in rows]
            if family == "contact":
                support = [item.vertices for item in items]
            elif family == "curvature":
                support = [shape.hinges[item.row] for item in items]
            else:
                support = [shape.faces[item.row] for item in items]
            ids = np.unique(np.concatenate(support))
            evaluator = SparseHeadLandmarks(self.head, indices=ids[:, None], weights=np.ones((len(ids), 1)))
            leaf, mesh = self._geometry_function(parameters, layout, position, obs, evaluator,
                                                 posed_only=family == "contact")
            leaf = leaf.requires_grad_()
            if obs is None:
                observed = mesh(leaf)
                reference = self.ref[ids]
            elif family == "contact":
                observed = mesh(leaf)
            else:
                reference, observed = mesh(leaf)
            index = lambda values: torch.as_tensor(np.searchsorted(ids, values), device=leaf.device)
            if family == "contact":
                output = contact_values(observed, ids, items, self.length)
            else:
                output = torch.stack(list(shape.cut_values(reference, observed, items, index, torch).values()))
            smooth = [item.smooth for item in items]
            if family in ("stretch_lower", "stretch_upper"):
                with torch.no_grad():
                    face = index(shape.faces[[item.row for item in items]])
                    eigenvalues = torch.linalg.eigvalsh(gram(reference[face], observed[face], torch))
                    gap = eigenvalues[:, 1] - eigenvalues[:, 0]
                    uncertainty = 64 * torch.finfo(leaf.dtype).eps * eigenvalues.abs().amax(dim=-1).clamp_min(1.)
                    smooth = [a and b for a, b in zip(smooth, (gap > uncertainty).tolist(), strict=True)]
            jac = _vjp_rows(output, leaf, parameters.config.lm.jacobian_rows)
            keys = [(*key, flag) for (key, _), flag in zip(rows, smooth, strict=True)]
            result.append(_row_block(output, jac, p, obs, "periocular_" + family, keys))
        return result

    @torch.enable_grad()
    def separate_shape(self, parameters, layout, position, step, seen):
        """Separate the linearized 2x2 PSD constraints without a global Jacobian."""
        if self.contact_only:
            return []
        found = {}
        for obs in (None, *range(len(parameters.observation_ids))):
            phase = "neutral" if obs is None else "posed"
            point, evaluate = self._geometry_function(parameters, layout, position, obs)
            direction = step.identity if obs is None else torch.cat((step.identity, step.local[obs]))
            coordinates, derivatives = torch.autograd.functional.jvp(evaluate, point, direction)
            if obs is None:
                vertices = (self.ref, coordinates)
                velocities = (torch.zeros_like(self.ref), derivatives)
            else:
                vertices, velocities = coordinates, derivatives
            for side in SIDES:
                domain = self.shapes[phase][side]

                def fields(a, b):
                    matrix, angle, _, _ = domain.fields(a, b, torch)
                    return matrix, angle

                y, dy = torch.autograd.functional.jvp(fields, vertices, velocities)
                matrix, angle = [(a + b).detach().cpu().numpy() for a, b in zip(y, dy, strict=True)]
                if not (np.isfinite(matrix).all() and np.isfinite(angle).all()):
                    raise FloatingPointError("Nonfinite linearized periocular PSD or curvature fields")
                for cut in domain.predicted_cuts(side, matrix, angle):
                    key = self.shape_key(obs, cut)
                    if key not in seen:
                        found[key] = cut
        seen.update(found)
        return self.linearize(parameters, layout, position, found)


    def separate_contact(self, parameters, layout, position, step, start, seen):
        from ..periocular.contact import Witness

        candidate = BlockVector(position.identity + step.identity, position.local + step.local)
        values = layout.unpack(parameters.values(), candidate)
        end = Snapshot(self.meshes(parameters, values), {}, {}, 0., {})
        hit = self.swept(parameters, layout, position, candidate, start, end)
        if hit["feasible"]:
            return [], None
        obs = hit["observation"]
        if "skin_face" not in hit or "globe_face" not in hit:
            # Depth or geometry path failure without a certified face-pair
            # separating normal. Exact line search will reject the segment.
            return [], hit
        side = hit["side"]
        af, bf = hit["skin_face"], hit["globe_face"]
        av, bv = self.topology.faces[[af, bf]]
        current = start.meshes[obs]
        gap, i, j, normal = self.contact._sat(current[av], current[bv], av, bv)
        key = (obs, "contact", side, "swept_face_pair", af, bf, i, j)
        bound = self.contact.crossings[side].get((af, bf), 0.)
        if key in seen or gap + bound < 0:
            return [], hit
        row = Witness("triangle_support", (af, bf), (i, j), (1., -1.), tuple(normal), bound)
        cuts = self.linearize(parameters, layout, position, {key: row})
        if float((cuts[0].slack + cuts[0].motion(step))[0]) >= -1e-10:
            return [], hit
        seen.add(key)
        return cuts, hit

    @torch.no_grad()
    def restoration_endpoint_cuts(self, start, rejection, seen):
        """Separate new endpoint violations at the unchanged restoration origin.

        Only existing geometric witnesses are used. A negative SAT gap for
        a previously noncrossing pair has no certified separating branch here;
        leave it unresolved rather than fabricate a feasible normal.
        """
        from ..periocular.contact import Witness
        if rejection.get("reason") != "new_or_deeper_penetration_during_restoration":
            return {}
        obs = rejection["observation"]
        mesh = start.meshes[obs]
        tol = numerical_length(mesh)
        found = {}
        for side, af, bf in rejection.get("new_crossings", ()):
            av, bv = self.topology.faces[[af, bf]]
            gap, i, j, direction = self.contact._sat(mesh[av], mesh[bv], av, bv)
            bound = self.contact.crossings[side].get((af, bf), 0.)
            if gap + bound < -tol:
                continue
            key = (obs, "contact", side, "restoration_new_pair", af, bf, i, j)
            if key not in seen:
                found[key] = Witness("triangle_support", (af, bf), (i, j), (1., -1.),
                                     tuple(direction), bound)
        for item in rejection.get("deeper_vertices", ()):
            side, vertex = item["key"]
            # Existing interior vertices already supply every tied closest
            # face in the original snapshot. Do not duplicate their rows.
            if (side, vertex) in start.contacts[obs].interior:
                continue
            depth = self.contact.signed_depth(side, vertex, mesh, tol)
            if depth > tol:
                continue  # contradictory exact origin, not a new exterior cut
            distance, nearest = self.contact._nearest(
                vertex, self.topology.globes[side],
                self.contact.spatial.tensor(mesh), tol)
            for face in nearest:
                key = (obs, "contact", side, "restoration_new_vertex", vertex, face)
                if key not in seen:
                    row = self.contact._vertex_face(vertex, face, mesh, on_surface=distance <= tol)
                    found[key] = Witness(row.kind, row.native, row.vertices, row.weights,
                                         row.direction, self.contact.interior[side].get(vertex, 0.),
                                         False)
        return found

    def _velocity(self, parameters, before, after, obs):
        """Upper bound on native vertex speed on the parameter segment.

        Product rule in the joint tree. Angular speed is bounded using the
        exponential map (head) and sum of rates of the three eye factors.
        A factor of two also bounds the clamped Rodrigues branch near zero.
        """
        from gnm.shape.gnm_common import vertex_positions_bind_pose

        alpha0, beta0, _, t0 = self._coords(parameters, before, obs)
        alpha1, beta1, _, t1 = self._coords(parameters, after, obs)
        bind0, bind1 = [vertex_positions_bind_pose(a, b, self.ref, self.head.vertex_identity_basis,
                         self.head.expression_basis)[0] for a, b in ((alpha0, beta0), (alpha1, beta1))]
        delta = (bind1 - bind0).norm(dim=-1)
        if obs is None:
            return delta.cpu().numpy(), True
        raw = (after.pose[obs] - before.pose[obs]).reshape(-1, 3)
        rate = {joint: 2 * raw[k].abs().sum() for k, joint in enumerate(parameters.selection.joints)}
        if not bool(raw.any()):
            # Fixed matrices make bind displacements and joint translations affine.
            return delta.cpu().numpy(), True
        zero = self.ref.new_zeros(())
        local = torch.stack([rate.get(joint, zero) for joint in self.joint_names])
        if self.corrective_norms is None:
            correction, velocity = zero, zero
        else:
            correction = 2 * self.corrective_norms.sum(dim=0)
            velocity = (local[:, None] * self.corrective_norms).sum(dim=0)
        joints0, joints1 = (self.head.joint_positions_bind_pose(a)[0] for a in (alpha0, alpha1))
        joint_delta = joints1 - joints0
        spin, motion = [], []
        for j, parent in enumerate(self.head.joint_parent_indices):
            if j == 0:
                spin.append(local[j])
                motion.append((joint_delta[j] + (t1 - t0)[0]).norm())
            else:
                arm = torch.maximum((joints0[j] - joints0[parent]).norm(), (joints1[j] - joints1[parent]).norm())
                motion.append(motion[parent] + spin[parent] * arm + (joint_delta[j] - joint_delta[parent]).norm())
                spin.append(spin[parent] + local[j])
        bound = self.ref.new_zeros(len(bind0))
        for j in range(len(self.joint_names)):
            dist = torch.maximum((bind0 - joints0[j]).norm(dim=-1), (bind1 - joints1[j]).norm(dim=-1))
            bound += self.head.skinning_weights[j].abs() * (spin[j] * (dist + correction)
                     + delta + velocity + joint_delta[j].norm() + motion[j])
        return bound.cpu().numpy(), False

    @torch.no_grad()
    def swept(self, parameters, layout, origin, candidate, start, end, *, restoration=False):
        base = parameters.values()
        before, after = layout.unpack(base, origin), layout.unpack(base, candidate)
        records = []
        for obs in start.meshes:
            a, b = start.meshes[obs], end.meshes[obs]
            if obs is None and torch.equal(origin.identity, candidate.identity):
                continue
            if (obs is not None and torch.equal(origin.identity, candidate.identity)
                    and torch.equal(origin.local[obs], candidate.local[obs])):
                continue
            speed, affine = self._velocity(parameters, before, after, obs)

            @lru_cache(maxsize=32)
            def path(t):
                if t == 0. or t == 1.:
                    return a if t == 0. else b
                point = BlockVector(origin.identity + t * (candidate.identity - origin.identity),
                                    origin.local + t * (candidate.local - origin.local))
                values = layout.unpack(base, point)
                return self.head(*self._coords(parameters, values, obs))[0].cpu().numpy()

            existing = ()
            restoring_depths = {}
            if restoration:
                existing = {key for key, row in start.contacts[obs].pairs.items() if row["contact"] == "crossing"}
                old_inside = start.contacts[obs].interior
                restoring_depths = {key: row["depth_m"] for key, row in old_inside.items() if not row["allowed"]}
                new = end.contacts[obs]
                tolerance = max(numerical_length(a), numerical_length(b))
                new_crossings = [list(key) for key, row in new.pairs.items()
                                 if key not in existing and row["contact"] == "crossing" and not row["allowed"]]
                deeper_vertices = [{"key": list(key), "before_m": old_inside.get(key, {}).get("depth_m", 0.),
                                    "after_m": row["depth_m"]}
                                   for key, row in new.interior.items() if not row["allowed"] and
                                   (key not in old_inside or row["depth_m"] > old_inside[key]["depth_m"] + tolerance)]
                if new_crossings or deeper_vertices:
                    return {"feasible": False, "reason": "new_or_deeper_penetration_during_restoration",
                            "observation": obs, "new_crossings": new_crossings,
                            "deeper_vertices": deeper_vertices, "numerical_tolerance_m": tolerance}
            check = swept_contacts(self.contact, path, speed, affine, restoring=existing,
                                   restoring_depths=restoring_depths, start_state=start.contacts[obs])
            check["observation"] = obs
            records.append(check)
            if not check["feasible"]:
                return check
        return {"feasible": True, "states": records}
