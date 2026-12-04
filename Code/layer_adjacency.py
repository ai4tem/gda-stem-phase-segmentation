"""Reject actual intersections with third-layer observed segments.

A nearby layer endpoint is not evidence that a candidate crosses that layer.
Use only observed segments; never extend endpoints or reject a cell merely
because a third-layer endpoint is closer. Cell-interior atoms, overlap and
interval-side occupancy are handled by the common candidate selector.
"""
import numpy as np
from scipy.spatial import cKDTree


def filter_nonadjacent_layer_quads(points, layers, candidates):
    points = np.asarray(points, dtype=float)
    segments, owners = [], []
    for layer in layers:
        ids = np.asarray(layer['indices'], dtype=int)
        if len(ids) < 2:
            continue
        xy = points[ids]
        for a, b in zip(xy[:-1], xy[1:]):
            segments.append([a, b])
            owners.append(int(layer['layer_id']))
    if not segments:
        return list(candidates), []
    segments = np.asarray(segments)
    owners = np.asarray(owners)
    mid = segments.mean(axis=1)
    half = np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1) / 2
    tree = cKDTree(mid)
    largest = float(half.max())
    kept, rejected = [], []

    def cross(a, b):
        return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

    for q in candidates:
        blocked = None
        for a, b in [(0, 3), (1, 2)]:
            start, end = np.asarray(q['pts'])[[a, b]]
            edge = end - start
            length = float(np.linalg.norm(edge))
            nearby = np.asarray(tree.query_ball_point((start + end) / 2, length / 2 + largest), dtype=int)
            nearby = nearby[~np.isin(owners[nearby], [q['layer_a'], q['layer_b']])]
            line = segments[nearby, 1] - segments[nearby, 0]
            offset = segments[nearby, 0] - start
            denominator = cross(edge, line)
            scale = length * np.linalg.norm(line, axis=1)
            transverse = np.abs(denominator) > 1e-10 * scale
            t = np.divide(cross(offset, line), denominator, out=np.full(len(nearby), np.nan), where=transverse)
            u = np.divide(cross(offset, edge), denominator, out=np.full(len(nearby), np.nan), where=transverse)
            hit = np.flatnonzero((t > 1e-9) & (t < 1 - 1e-9) & (u >= -1e-9) & (u <= 1 + 1e-9))
            if len(hit):
                k = min(hit, key=lambda k: (float(t[k]), int(owners[nearby[k]])))
                index = nearby[k]
                blocked = dict(point_indices=[int(i) for i in q['indices']],
                    layer_a=int(q['layer_a']), layer_b=int(q['layer_b']),
                    blocking_layer=int(owners[index]), cross_edge=[int(q['indices'][a]), int(q['indices'][b])],
                    intersection=(start + t[k] * edge).tolist(),
                    obstruction='observed_layer_segment')
                break
        if blocked is None:
            kept.append(q)
        else:
            rejected.append(blocked)
    return kept, rejected
