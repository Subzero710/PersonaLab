"""Batched FP64 affine contact witnesses, with the original frozen weights."""
from dataclasses import replace

import numpy as np
import torch


def contact_values(observed, ids, items, length):
    """Evaluate every witness, retaining the original order and coefficients.

    Grouping by arity avoids materializing individual autograd graphs for each witness.
    """
    values, positions = [], []
    by_arity = {}
    for i, item in enumerate(items):
        by_arity.setdefault(len(item.vertices), []).append((i, item))
    for group in by_arity.values():
        positions.extend(i for i, _ in group)
        rows = [item for _, item in group]
        index = torch.as_tensor(np.searchsorted(ids, [item.vertices for item in rows]),
                                device=observed.device, dtype=torch.long)
        weights = observed.new_tensor([item.weights for item in rows])
        directions = observed.new_tensor([item.direction for item in rows])
        offsets = observed.new_tensor([item.offset for item in rows])
        displacement = (observed[index] * weights[..., None]).sum(dim=1)
        # Same signed affine witness (no soft minimum, sampled rows or penalty).
        values.append(((displacement * directions).sum(dim=-1) + offsets) / length)
    order = torch.as_tensor(np.argsort(positions), device=observed.device, dtype=torch.long)
    return torch.cat(values).index_select(0, order)

def restoration_bounds(rows, target):
    """Intersect the merit bound with every original contact no-worsening row.

    s + Jd >= -target and s + Jd >= min(s, 0) for contact. Other
    calibrated shape rows retain the original merit condition. These are
    frozen-branch linear conditions, not a nonlinear contact certificate.
    """
    result = []
    for row in rows:
        if row.name == "periocular_contact":
            relaxation = (-row.slack).clamp(min=0., max=target)
            result.append(replace(row, slack=row.slack + relaxation))
        else:
            result.append(replace(row, slack=row.slack + target))
    return result
