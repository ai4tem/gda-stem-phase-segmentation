from __future__ import annotations

import numpy as np

EPS = 1e-12
COORD_COLUMNS = [f"x{i}" for i in range(1, 9)]
PHASE_FEATURE_COLUMNS = ["f1", "f2"]
PHASE_FEATURE_SCHEMA = "layer_order_v1"
LABELED_FEATURE_SCHEMA = "o3_reference_layer_v1"
FEATURE_PROTOCOL = "labeled_o3_reference_real_layer_v1"
LABELED_QUAD_VERTEX_ORDER = "O3_reference_top_left;top_right;bottom_right;bottom_left"
LAYER_QUAD_VERTEX_ORDER = "top_left;top_right;bottom_right;bottom_left"
NEIGHBOR_FEATURE_COLUMNS = ["neighbor_distance_ratio", "neighbor_angle_deviation_deg"]


def polygon_area(quad: np.ndarray) -> float:
    x = quad[:, 0]
    y = quad[:, 1]
    return abs(0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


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


def canonical_layer_quad(points: np.ndarray, tangent: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=float)
    return points[layer_quad_order_indices(points, tangent)]


def canonical_annotation_quad(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=float)
    if points.shape != (4, 2):
        raise ValueError("A quadrilateral must contain four xy points.")
    quad = order_boundary(points)
    lengths = np.linalg.norm(np.roll(quad, -1, axis=0) - quad, axis=1)
    if lengths[0] + lengths[2] > lengths[1] + lengths[3]:
        quad = np.roll(quad, -1, axis=0)
    return quad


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
    features = phase_features(quad)
    flat = [float(value) for point in quad for value in point]
    row = {column: flat[idx] for idx, column in enumerate(COORD_COLUMNS)}
    row.update(features)
    return row


def estimate_o3_reference(shapes: list[dict]) -> tuple[np.ndarray, dict]:
    angles = []
    shape_ids = []
    for shape_id, shape in enumerate(shapes):
        points = np.asarray(shape.get("points", []), dtype=float)
        if str(shape.get("label")) != "3" or points.shape != (4, 2):
            continue
        if (
            not np.isfinite(points).all()
            or not is_convex_quad(points)
            or polygon_area(order_boundary(points)) <= EPS
        ):
            continue
        quad = canonical_annotation_quad(points)
        vectors = np.array([quad[1] - quad[0], quad[2] - quad[3]])
        edge_angles = np.arctan2(vectors[:, 1], vectors[:, 0])
        axial = np.exp(2j * edge_angles).mean()
        angles.append(float(np.angle(axial) / 2))
        shape_ids.append(shape_id)
    if not angles:
        raise ValueError("No valid O3 reference motifs; supply a layer direction explicitly before training.")
    resultant = np.exp(2j * np.array(angles)).mean()
    direction = float(np.angle(resultant) / 2)
    deviations = np.abs(np.angle(np.exp(2j * (np.array(angles) - direction)))) / 2
    if np.max(np.degrees(deviations)) > 15.0:
        raise ValueError(
            "O3 references span multiple directions; define orientation regions before training."
        )
    tangent = canonical_axis(np.array([np.cos(direction), np.sin(direction)]))
    return tangent, {
        "angle_deg_mod180": float(np.degrees(direction) % 180),
        "num_O3_references": len(angles),
        "reference_shape_indices": shape_ids,
        "max_axial_deviation_deg": float(np.degrees(deviations).max()),
        "axial_resultant_length": float(abs(resultant)),
    }
