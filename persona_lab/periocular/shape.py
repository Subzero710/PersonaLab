"""Exact empirical stretch and signed curvature inequalities and PSD cuts."""
from dataclasses import dataclass

import numpy as np

from .geometry import (areas, dihedral_circle, gram, numerical_length,
                       valid_triangles, wrap)


@dataclass(frozen=True)
class ShapeCut:
    side: str
    family: str
    row: int
    direction: tuple = ()
    smooth: bool = True


@dataclass
class ShapeState:
    gram: np.ndarray
    eigenvalues: np.ndarray
    angle_margin: np.ndarray
    report: dict
    cuts: tuple
    violation: float


class ShapeDomain:
    def __init__(self, topology, intervals):
        self.topology = topology
        self.faces = topology.faces[intervals["face_ids"]]
        self.hinges = np.asarray(intervals["hinge_vertices"], dtype=np.int64)
        self.lower2 = np.square(intervals["stretch_lower"])
        self.upper2 = np.square(intervals["stretch_upper"])
        self.scale = np.maximum(1., self.upper2)
        self.center = np.asarray(intervals["angle_center"])
        self.half = np.asarray(intervals["angle_half_width"])

    def fields(self, reference, observed, xp=np, face_row=slice(None), hinge_row=slice(None)):
        to = ((lambda value: value) if xp is np else reference.new_tensor)
        rf, of = reference[self.faces[face_row]], observed[self.faces[face_row]]
        rh, oh = reference[self.hinges[hinge_row]], observed[self.hinges[hinge_row]]
        # Equivalent to atan2 angle subtraction on the circle. Differentiate
        # this representation across the atan2 branch cut.
        c0, s0 = dihedral_circle(rh, xp)
        c1, s1 = dihedral_circle(oh, xp)
        cosine, sine = c1 * c0 + s1 * s0, s1 * c0 - c1 * s0
        center = to(self.center[hinge_row])
        angular_margin = cosine * xp.cos(center) + sine * xp.sin(center) - to(np.cos(self.half[hinge_row]))
        return gram(rf, of, xp), angular_margin, cosine, sine

    def _spectral(self, matrix, side, tolerance):
        values, vectors = np.linalg.eigh(matrix)
        result = []
        lower = (values[:, 0] - self.lower2) / self.scale
        upper = (self.upper2 - values[:, 1]) / self.scale
        ties = np.abs(values[:, 1] - values[:, 0]) <= 64 * np.finfo(float).eps * (
            np.maximum(1., np.abs(values).max(axis=-1)))
        for family, margins, column in (("stretch_lower", lower, 0), ("stretch_upper", upper, 1)):
            for i in np.flatnonzero(margins <= tolerance):
                direction = vectors[i, :, column]
                direction = direction * (1 if direction[np.argmax(abs(direction))] > 0 else -1)
                result.append(ShapeCut(side, family, int(i), tuple(direction), not bool(ties[i])))
                if ties[i]:
                    other = vectors[i, :, 1 - column]
                    other = other * (1 if other[np.argmax(abs(other))] > 0 else -1)
                    result.append(ShapeCut(side, family, int(i), tuple(other), False))
        return values, lower, upper, result

    def predicted_cuts(self, side, matrix, angle_margin):
        _, _, _, cuts = self._spectral(matrix, side, -1e-10)
        return (*cuts, *(ShapeCut(side, "curvature", int(i)) for i in np.flatnonzero(angle_margin < -1e-10)))

    def evaluate(self, reference, observed, side, tolerance=1e-10):
        ids = self.topology.patches[side].faces
        zero = ids[~valid_triangles(observed[self.faces], numerical_length(observed))]
        if not valid_triangles(reference[self.faces], numerical_length(reference)).all():
            raise ValueError(f"{side} reference contains a singular material triangle")
        matrix = gram(reference[self.faces], observed[self.faces])
        lam, low, high, cuts = self._spectral(matrix, side, tolerance)
        if len(zero):
            # Curvature is undefined on a degenerate hinge. Report the exact
            # triangles and prevent an ill-defined Jacobian.
            bad_hinges = np.isin(self.topology.patches[side].hinge_faces, zero).any(axis=-1)
            angle_margin = np.full(len(self.hinges), np.nan)
            cosine = np.full(len(self.hinges), np.nan)
            sine = cosine.copy()
            c0, s0 = dihedral_circle(reference[self.hinges[~bad_hinges]])
            c1, s1 = dihedral_circle(observed[self.hinges[~bad_hinges]])
            cosine[~bad_hinges], sine[~bad_hinges] = c1 * c0 + s1 * s0, s1 * c0 - c1 * s0
            angle_margin[~bad_hinges] = (cosine[~bad_hinges] * np.cos(self.center[~bad_hinges])
                + sine[~bad_hinges] * np.sin(self.center[~bad_hinges]) - np.cos(self.half[~bad_hinges]))
        else:
            _, angle_margin, cosine, sine = self.fields(reference, observed)
        cuts.extend(ShapeCut(side, "curvature", int(i)) for i in np.flatnonzero(angle_margin <= tolerance))
        values = np.sqrt(np.maximum(0., lam))
        anisotropy = np.divide(values[:, 1], values[:, 0], out=np.full(len(values), np.inf), where=values[:, 0] > 0)
        angle = np.arctan2(sine, cosine)
        hinge_ids = self.topology.patches[side].hinge_faces
        report = {"stretch_min": float(values[:, 0].min()), "stretch_max": float(values[:, 1].max()),
                  "anisotropy_max": float(anisotropy.max()) if np.isfinite(anisotropy).all() else None,
                  "triangle_area_min_m2": float(areas(observed[self.faces]).min()),
                  "degenerate_faces": zero.tolist(), "singular_hinges": hinge_ids[~np.isfinite(angle)].tolist(),
                  "max_abs_dihedral_change_rad": float(np.max(np.abs(angle[np.isfinite(angle)])))
                      if np.isfinite(angle).any() else None,
                  "stretch_violations": [
                      {"face": int(ids[i]), "sigma_min": float(values[i, 0]), "sigma_max": float(values[i, 1]),
                       "lower": float(np.sqrt(self.lower2[i])), "upper": float(np.sqrt(self.upper2[i]))}
                      for i in np.flatnonzero((low < 0) | (high < 0))],
                  "curvature_violations": [
                      {"edge": self.hinges[i, :2].tolist(), "faces": hinge_ids[i].tolist(),
                       "change_rad": float(angle[i]), "deviation_rad": float(wrap(angle[i] - self.center[i])),
                       "half_width_rad": float(self.half[i])} for i in np.flatnonzero(angle_margin < 0)]}
        violation = float(max(0., -low.min(), -high.min(), -angle_margin.min())) if len(angle) else float(max(0., -low.min(), -high.min()))
        if len(zero) or not np.isfinite(angle_margin).all():
            violation = np.inf
        return ShapeState(matrix, lam, angle_margin, report, tuple(cuts), violation)

    def cut_values(self, reference, observed, cuts, index, xp):
        """Evaluate fixed directional cuts with differentiable current geometry."""
        values = {}
        for family in ("stretch_lower", "stretch_upper", "curvature"):
            chosen = [(i, row) for i, row in enumerate(cuts) if row.family == family]
            if not chosen:
                continue
            row = np.asarray([cut.row for _, cut in chosen])
            if family == "curvature":
                ih = index(self.hinges[row])
                c0, s0 = dihedral_circle(reference[ih], xp)
                c1, s1 = dihedral_circle(observed[ih], xp)
                center = reference.new_tensor(self.center[row])
                slack = ((c1 * c0 + s1 * s0) * xp.cos(center) + (s1 * c0 - c1 * s0) * xp.sin(center)
                         - reference.new_tensor(np.cos(self.half[row])))
            else:
                face = index(self.faces[row])
                matrix = gram(reference[face], observed[face], xp)
                direction = reference.new_tensor([cut.direction for _, cut in chosen])
                value = xp.einsum("ni,nij,nj->n", direction, matrix, direction)
                bounds = self.lower2 if family == "stretch_lower" else self.upper2
                difference = value - reference.new_tensor(bounds[row])
                slack = difference / reference.new_tensor(self.scale[row])
                if family == "stretch_upper":
                    slack = -slack
            values.update((i, s) for (i, _), s in zip(chosen, slack.unbind(), strict=True))
        return values
