from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

EPS = 1e-12
COORD_COLUMNS = [f"x{i}" for i in range(1, 9)]
PHASE_FEATURE_COLUMNS = ["f1", "f2"]
FEATURE_PROTOCOL = "labeled_o3_reference_real_layer_v1"
LAYER_QUAD_VERTEX_ORDER = "top_left;top_right;bottom_right;bottom_left"
NEIGHBOR_FEATURE_COLUMNS = ["neighbor_distance_ratio", "neighbor_angle_deviation_deg"]


def polygon_area(quad: np.ndarray) -> float:
    return abs(polygon_signed_area(quad))


def polygon_signed_area(quad: np.ndarray) -> float:
    quad = np.asarray(quad, dtype=float)
    x = quad[:, 0]
    y = quad[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def order_boundary(points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=float)
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    return pts[np.argsort(angles)]


def is_convex_quad(points: np.ndarray) -> bool:
    quad = order_boundary(points)
    cross_products = []
    for idx in range(4):
        first = quad[(idx + 1) % 4] - quad[idx]
        second = quad[(idx + 2) % 4] - quad[(idx + 1) % 4]
        cross_products.append(float(first[0] * second[1] - first[1] * second[0]))
    return all(value >= -EPS for value in cross_products) or all(value <= EPS for value in cross_products)


def canonical_axis(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=float)
    norm = float(np.linalg.norm(vector))
    if norm <= EPS:
        return np.array([1.0, 0.0], dtype=float)
    axis = vector / norm
    if axis[0] < 0.0 or (abs(float(axis[0])) <= EPS and axis[1] < 0.0):
        axis = -axis
    return axis


def oriented_layer_basis(tangent: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tangent = canonical_axis(tangent)
    normal = np.array([-tangent[1], tangent[0]], dtype=float)
    if normal[1] < 0.0 or (abs(float(normal[1])) <= EPS and normal[0] < 0.0):
        normal = -normal
    return tangent, normal


def layer_quad_order_indices(points: np.ndarray, tangent: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=float)
    if points.shape != (4, 2):
        raise ValueError("A quadrilateral must contain four xy points.")
    tangent = np.asarray(tangent, dtype=float)
    if tangent.shape != (2,) or not np.isfinite(tangent).all() or np.linalg.norm(tangent) <= EPS:
        raise ValueError("A finite nonzero layer tangent is required.")
    tangent, normal = oriented_layer_basis(tangent)
    t = points @ tangent
    n = points @ normal
    normal_order = np.argsort(n, kind="mergesort")
    top = normal_order[:2]
    bottom = normal_order[2:]
    top = top[np.argsort(t[top], kind="mergesort")]
    bottom = bottom[np.argsort(t[bottom], kind="mergesort")]
    return np.asarray([top[0], top[1], bottom[1], bottom[0]], dtype=int)


def quad_side_lengths(points: np.ndarray) -> np.ndarray:
    quad = np.asarray(points, dtype=float)
    return np.linalg.norm(np.roll(quad, -1, axis=0) - quad, axis=1).astype(float)


def quad_inner_angles_deg(points: np.ndarray) -> np.ndarray:
    quad = np.asarray(points, dtype=float)
    angles = []
    for idx in range(4):
        incoming = quad[(idx - 1) % 4] - quad[idx]
        outgoing = quad[(idx + 1) % 4] - quad[idx]
        denominator = float(np.linalg.norm(incoming) * np.linalg.norm(outgoing))
        if denominator <= EPS:
            return np.full(4, np.nan, dtype=float)
        cosine = float(np.dot(incoming, outgoing) / denominator)
        angles.append(float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))))
    return np.asarray(angles, dtype=float)


def axis_angle_deg(vector: np.ndarray) -> float:
    vector = np.asarray(vector, dtype=float)
    if float(np.linalg.norm(vector)) <= EPS:
        return np.nan
    return float(np.mod(np.degrees(np.arctan2(vector[1], vector[0])), 180.0))


def _axis_angle_difference(angle_first: float, angle_second: float) -> float:
    if not np.isfinite(angle_first) or not np.isfinite(angle_second):
        return np.inf
    difference = abs(angle_first - angle_second) % 180.0
    return float(min(difference, 180.0 - difference))


def opposite_side_metrics(points: np.ndarray) -> dict[str, float]:
    quad = np.asarray(points, dtype=float)
    edges = np.roll(quad, -1, axis=0) - quad
    lengths = np.linalg.norm(edges, axis=1)
    angles = [axis_angle_deg(edge) for edge in edges]
    angle_02 = _axis_angle_difference(angles[0], angles[2])
    angle_13 = _axis_angle_difference(angles[1], angles[3])
    return {
        "ang_01_23": float(angle_02),
        "ang_12_30": float(angle_13),
        "ratio_01_23": float(min(lengths[0], lengths[2]) / (max(lengths[0], lengths[2]) + EPS)),
        "ratio_12_30": float(min(lengths[1], lengths[3]) / (max(lengths[1], lengths[3]) + EPS)),
    }


def diagonal_length_mismatch(points: np.ndarray) -> float:
    quad = np.asarray(points, dtype=float)
    first = float(np.linalg.norm(quad[2] - quad[0]))
    second = float(np.linalg.norm(quad[3] - quad[1]))
    return float(abs(first - second) / (first + second + EPS))


def rectangle_score(
    points: np.ndarray, target_angle_deg: float = 90.0, *, angles: np.ndarray | None = None
) -> float:
    quad = np.asarray(points, dtype=float)
    angles = quad_inner_angles_deg(quad) if angles is None else angles
    opposite = opposite_side_metrics(quad)
    targets = np.array([float(target_angle_deg), 180.0 - float(target_angle_deg)], dtype=float)
    deviations = np.min(np.abs(angles[:, None] - targets[None, :]), axis=1)
    angle_rms = float(np.sqrt(np.mean(deviations**2)))
    max_angle = float(np.max(deviations))
    parallel = float(0.5 * (opposite["ang_01_23"] + opposite["ang_12_30"]))
    length_mismatch = float(0.5 * ((1.0 - opposite["ratio_01_23"]) + (1.0 - opposite["ratio_12_30"])))
    diagonal = diagonal_length_mismatch(quad)
    score = angle_rms + 0.35 * max_angle + 0.60 * parallel + 25.0 * length_mismatch + 25.0 * diagonal
    return float(score)


def neighbor_edge_features(
    first: np.ndarray, second: np.ndarray, tangent: np.ndarray, spacing: float
) -> dict[str, float]:
    delta = np.asarray(second, dtype=float) - np.asarray(first, dtype=float)
    distance = float(np.linalg.norm(delta))
    tangent, _ = oriented_layer_basis(tangent)
    if distance <= EPS or not np.isfinite(distance) or float(spacing) <= EPS:
        return {column: np.nan for column in NEIGHBOR_FEATURE_COLUMNS}
    cosine = abs(float(np.dot(delta / distance, tangent)))
    angle = float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))
    return {
        "neighbor_distance_ratio": float(distance / float(spacing)),
        "neighbor_angle_deviation_deg": angle,
    }


def phase_features(points: np.ndarray) -> dict[str, float]:
    quad = np.asarray(points, dtype=float)
    if quad.shape != (4, 2):
        raise ValueError("An ordered quadrilateral must contain four xy points.")
    invalid = {"f1": np.nan, "f2": np.nan}
    if not np.isfinite(quad).all():
        return invalid
    edges = np.roll(quad, -1, axis=0) - quad
    turns = edges[:, 0] * np.roll(edges[:, 1], -1) - edges[:, 1] * np.roll(edges[:, 0], -1)
    if not (np.all(turns > EPS) or np.all(turns < -EPS)):
        return invalid
    area = polygon_area(quad)
    if not np.isfinite(area) or area <= EPS:
        return invalid

    a, b, c, d = quad
    b1 = b - a
    b2 = c - d
    h1 = d - a
    h2 = c - b
    b1_norm = float(np.linalg.norm(b1))
    b2_norm = float(np.linalg.norm(b2))
    if b1_norm <= EPS or b2_norm <= EPS:
        return invalid

    f1_value = 0.5 * (b1_norm * b1_norm + b2_norm * b2_norm) / area
    f2_value = abs(float(np.dot(0.5 * (b1 + b2), 0.5 * (h1 + h2))) / area)

    return {"f1": float(f1_value), "f2": float(f2_value)}


def quad_row(points: np.ndarray) -> dict[str, float]:
    quad = np.asarray(points, dtype=float)
    return {**dict(zip(COORD_COLUMNS, quad.flat)), **phase_features(quad)}



def cross2d(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def filter_nonadjacent_layer_quads(points, layers, candidates):
    """Discard cells whose cross-layer edges intersect an observed third layer."""
    if not candidates:
        return []
    segment_ids = [(a, b, layer["layer_id"]) for layer in layers
                   for a, b in zip(layer["indices"], layer["indices"][1:])]
    a, b, owners = np.asarray(segment_ids).T
    starts, ends = points[a], points[b]
    vectors = ends - starts
    lengths = np.linalg.norm(vectors, axis=1)
    tree = cKDTree((starts + ends) / 2)
    max_length = lengths.max()

    def crosses_layer(start, end, pair):
        edge = end - start
        length = np.linalg.norm(edge)
        near = np.asarray(tree.query_ball_point((start + end) / 2, (length + max_length) / 2), dtype=int)
        near = near[~np.isin(owners[near], pair)]
        lines, offsets = vectors[near], starts[near] - start
        denominator = cross2d(edge, lines)
        transverse = np.abs(denominator) > 1e-10 * (length * lengths[near])
        t = np.divide(cross2d(offsets, lines), denominator, where=transverse, out=np.full(len(near), np.nan))
        u = np.divide(cross2d(offsets, edge), denominator, where=transverse, out=np.full(len(near), np.nan))
        return np.any((t > 1e-9) & (t < 1 - 1e-9) & (u >= -1e-9) & (u <= 1 + 1e-9))

    return [q for q in candidates if not any(crosses_layer(q["pts"][a], q["pts"][b], (q["layer_a"], q["layer_b"]))
                                             for a, b in ((0, 3), (1, 2)))]
