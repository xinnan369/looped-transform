"""The fixed cell/slot geometry and bipartite coverage bounds for LC-008A."""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from loopcrowd.inference import tile_axis


def tile_bounds(width, height):
    visible, owned = [], []
    for top, y_min, y_max in tile_axis(height, 512, 128):
        for left, x_min, x_max in tile_axis(width, 512, 128):
            visible.append((left, top, min(left + 512, width), min(top + 512, height)))
            owned.append((x_min, y_min, x_max, y_max))
    return np.asarray(visible), np.asarray(owned)


def feasible_matches(n_candidates, n_points, rows, heads):
    graph = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, heads)), shape=(n_candidates, n_points))
    return int(np.count_nonzero(maximum_bipartite_matching(graph, perm_type="column") >= 0))


def cell_capacity(points, boxes, ownership):
    """Bound slots using tile-local half-open cells and strict offset interiors."""
    capacity = {}
    for name, region in (("visible", boxes), ("owned", ownership)):
        point_ids, slot_ids, strict_points, strict_slots, cells = [], [], [], [], {}
        for tile, (left, top, right, bottom) in enumerate(region):
            inside = np.flatnonzero(((points >= [left, top]) & (points < [right, bottom])).all(axis=1))
            offsets = points[inside] - boxes[tile, :2]
            for gt, (x, y) in zip(inside, offsets, strict=True):
                cell = (tile, int(y // 4), int(x // 4))
                first_slot = cells.setdefault(cell, 2 * len(cells))
                point_ids.extend((gt, gt))
                slot_ids.extend((first_slot, first_slot + 1))
                if x % 4 and y % 4:
                    strict_points.extend((gt, gt))
                    strict_slots.extend((first_slot, first_slot + 1))
        n_slots = 2 * len(cells)
        nominal = feasible_matches(n_slots, len(points), np.asarray(slot_ids, dtype=int),
                                   np.asarray(point_ids, dtype=int))
        interior = feasible_matches(n_slots, len(points), np.asarray(strict_slots, dtype=int),
                                    np.asarray(strict_points, dtype=int))
        capacity[name] = dict(gt=len(points), gt_with_cell=len(set(point_ids)),
                              gt_with_strict_interior_cell=len(set(strict_points)),
                              half_open_slot_capacity=nominal, strict_interior_capacity=interior,
                              overflow_or_uncovered=len(points) - nominal)
    return capacity
