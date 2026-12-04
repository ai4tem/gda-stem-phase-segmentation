from __future__ import annotations
import itertools
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN
from sklearn.svm import SVC
from geometry_features import (
    LAYER_QUAD_VERTEX_ORDER,
    canonical_axis,
    is_convex_quad,
    layer_quad_order_indices,
    neighbor_edge_features,
    polygon_area as polygon_area_abs,
    polygon_signed_area as polygon_area_signed,
    quad_inner_angles_deg as quad_angles_deg,
    quad_side_lengths,
    rectangle_score,
)

PathLike = Union[str, Path]
EPS = 1e-12
OVERLAP_AREA_ABS_TOL = 1e-06
OVERLAP_AREA_REL_TOL = 1e-08
NEAR_ORTHOGONAL_TILT_DEADZONE_FACTOR = 0.2
LAYER_PROJECTION_DBSCAN_EPS_FACTORS = (0.22, 0.28, 0.34, 0.42, 0.52, 0.62, 0.72, 0.82, 0.92)
LAYER_PROJECTION_DBSCAN_MIN_SAMPLES = 2
LAYER_PROJECTION_NOISE_ASSIGN_FACTOR = 1.1
SAME_LAYER_MAX_DISTANCE_RATIO = 1.6
SAME_LAYER_MAX_ANGLE_DEVIATION_DEG = 15.0
QUAD_MAX_CROSS_LAYER_DISTANCE_RATIO = 3.0
QUAD_MIN_CROSS_LAYER_NORMAL_RATIO = 0.5
QUAD_INTERNAL_ANGLE_RANGE_DEG = (50.0, 130.0)
ROBUST_LAYER_EDGE_MODIFIED_Z_LIMIT = 3.5
ROBUST_LAYER_EDGE_MIN_LOCAL_INTERVALS = 5
ROBUST_LAYER_EDGE_MIN_LENGTH_RATIO = 0.75
ROBUST_LAYER_EDGE_MAX_LENGTH_RATIO = 1.0 / ROBUST_LAYER_EDGE_MIN_LENGTH_RATIO
GAP_REPAIR_MAX_LOCAL_INDEX_STEP = 3
LOCAL_DIRECTION_CLASS_MAX_CLASSES = 4
LOCAL_DIRECTION_CLASS_MIN_POINTS = 12
LOCAL_DIRECTION_CLASS_MIN_FRACTION = 0.25
LOCAL_DIRECTION_CLASS_MIN_SEPARATION_DEG = 7.5
ORIENTATION_DBSCAN_TOLERANCE_DEG = 5.0
ORIENTATION_DBSCAN_MIN_FRACTION_FOR_CORE = 0.01
ORIENTATION_LINEAR_SVM_C = 1.0
ORIENTATION_SPATIAL_MIN_TRAINING_AGREEMENT = 0.85
LAYER_DIRECTION_SIGN_EPS_DEG = 0.5
USE_MULTI_ORIENTATION = True
DBSCAN_OUTLIER_FILTER = True
DBSCAN_EPS_FACTOR = 2.0
DBSCAN_MIN_SAMPLES = 3
ISOLATED_TILT_BLOCK_MAX_QUADS = 2
TRIANGULAR_GAP_MAX_EDGE_RATIO = 2.5
TRIANGULAR_GAP_NEARBY_RATIO = 2.0
ISOLATED_TILT_REORIENTATION_RADIUS_RATIO = 2.5
ISOLATED_TILT_MAX_LOCAL_CANDIDATES = 16
_LAYER_GEOMETRY_KEYS = {
    "layer_id",
    "indices",
    "t",
    "n",
    "mean_n",
    "std_n",
    "t_min",
    "t_max",
    "t_span",
    "layer_source",
}


_DIRECTION_CLASS_FIELDS = {
    "direction_class_fraction_threshold": ("direction_fraction_threshold", float),
    "direction_class_fallback_to_dominant": ("fallback_to_dominant_direction", bool),
    "direction_class_method": ("angle_source", str),
    "direction_cluster_feature": ("direction_cluster_feature", str),
    "direction_class_assignment_policy": ("direction_class_assignment_policy", str),
    "direction_class_separation_deg": ("separation_deg", float),
    "direction_class_num_classes": ("num_classes", int),
    "direction_class_min_separation_deg": ("min_separation_deg", float),
    "direction_class_max_separation_deg": ("max_separation_deg", float),
}
_ORIENTATION_DEFAULTS = {
    "orientation_dbscan_eps": np.nan,
    "orientation_dbscan_tolerance_deg": np.nan,
    "orientation_dbscan_min_samples": 0,
    "orientation_dbscan_noise_fraction": np.nan,
    "orientation_dbscan_raw_clusters": 0,
    "orientation_dbscan_retained_clusters": 0,
    "orientation_spatial_partition_applied": False,
    "orientation_spatial_classifier": "single_orientation",
    "orientation_spatial_svm_c": np.nan,
    "orientation_spatial_svm_training_points": 0,
    "orientation_spatial_svm_training_agreement": np.nan,
    "orientation_angle_spatial_agreement": np.nan,
    "orientation_spatial_svm_support_vectors_per_class": [],
    "orientation_spatial_svm_boundary_coefficients_xyb": [],
}


def _quad_pair(q):
    return (int(q["layer_a"]), int(q["layer_b"]))


def _group_quads_by_pair(quads):
    groups = {}
    for q in quads:
        groups.setdefault(_quad_pair(q), []).append(q)
    return groups


def _upward_normal(tangent):
    normal = np.array([-tangent[1], tangent[0]], dtype=float)
    return -normal if normal[1] < 0 else normal


def _quad_key(q):
    return tuple(sorted((int(value) for value in q.get("indices", []))))


def _sort_and_number_quads(quads):
    quads.sort(key=lambda q: (int(q["layer_a"]), int(q["layer_b"]), float(q["topology_t_center"])))
    for quad_id, q in enumerate(quads):
        q["quad_id"] = int(quad_id)


def _layer_vector(layer, fallback=(1.0, 0.0)):
    return np.asarray(
        [
            float(layer.get(f"single_layer_direction_{axis}", default))
            for axis, default in zip("xy", fallback)
        ],
        dtype=float,
    )


def _layer_tangent(layer):
    return canonical_axis(_layer_vector(layer))


def _layer_geometry(pts_xy, idx, tangent, normal):
    t, n = (pts_xy[idx] @ tangent, pts_xy[idx] @ normal)
    return {
        "indices": idx,
        "t": t,
        "n": n,
        "mean_n": float(np.mean(n)),
        "std_n": float(np.std(n)) if len(n) > 1 else 0.0,
        "t_min": float(np.min(t)),
        "t_max": float(np.max(t)),
        "t_span": float(np.max(t) - np.min(t)) if len(t) > 1 else 0.0,
    }


def _layer_record(pts_xy, idx, tangent, normal, source):
    idx = idx[np.argsort(pts_xy[idx] @ tangent)]
    return {
        "layer_id": -1,
        **_layer_geometry(pts_xy, idx, tangent, normal),
        "is_half_layer": False,
        "layer_source": source,
        "single_layer_direction_x": float(tangent[0]),
        "single_layer_direction_y": float(tangent[1]),
    }


def _rebuild_layer(pts_xy, indices, tangent, normal, layer, suffix):
    rebuilt = make_single_layer_with_tangent(
        pts_xy, indices, tangent, normal, source=f"{layer.get('layer_source', 'layer')}_{suffix}"
    )
    rebuilt.update({key: value for key, value in layer.items() if key not in _LAYER_GEOMETRY_KEYS})
    return rebuilt


class _QuadSpatialIndex:
    def __init__(self, cell_size):
        self.cell_size = cell_size
        self.quads = []
        self.boxes = []
        self.buckets = {}

    def bucket_keys(self, minimum, maximum):
        lo = np.floor(np.asarray(minimum, dtype=float) / self.cell_size).astype(int)
        hi = np.floor(np.asarray(maximum, dtype=float) / self.cell_size).astype(int)
        return [
            (int(ix), int(iy))
            for ix in range(int(lo[0]), int(hi[0]) + 1)
            for iy in range(int(lo[1]), int(hi[1]) + 1)
        ]

    def add(self, q):
        qpts = np.asarray(q["pts"], dtype=float)
        bounds = (np.min(qpts, axis=0), np.max(qpts, axis=0))
        index = len(self.quads)
        self.quads.append(q)
        self.boxes.append(bounds)
        for key in self.bucket_keys(*bounds):
            self.buckets.setdefault(key, []).append(index)

    def neighbor_indices(self, q):
        qpts = np.asarray(q["pts"], dtype=float)
        q_min, q_max = (np.min(qpts, axis=0), np.max(qpts, axis=0))
        indices = sorted({i for key in self.bucket_keys(q_min, q_max) for i in self.buckets.get(key, [])})
        for i in indices:
            other_min, other_max = self.boxes[i]
            if not (np.any(q_max <= other_min + 1e-09) or np.any(other_max <= q_min + 1e-09)):
                yield i

    def neighbors(self, q):
        return (self.quads[i] for i in self.neighbor_indices(q))


def same_layer_edge_decision(features: Mapping[str, float]) -> Tuple[bool, str]:
    distance_ratio = float(features.get("neighbor_distance_ratio", np.inf))
    angle_deviation = float(features.get("neighbor_angle_deviation_deg", np.inf))
    accepted = bool(
        np.isfinite(distance_ratio)
        and distance_ratio <= SAME_LAYER_MAX_DISTANCE_RATIO
        and np.isfinite(angle_deviation)
        and (angle_deviation <= SAME_LAYER_MAX_ANGLE_DEVIATION_DEG)
    )
    return (True, "deterministic_continuity") if accepted else (False, "distance_or_angle_limit")


def load_atom_coordinates_from_txt(file_path: Path) -> pd.DataFrame:
    df = pd.read_csv(file_path, sep="[\\s,;]+", engine="python", comment="#", header=None)
    if df.shape[1] < 2:
        raise ValueError("Coordinate files require at least two columns in y, x order.")
    if df.iloc[0, :2].tolist() == ["y", "x"]:
        df = df.iloc[1:].reset_index(drop=True)
    coords = df.iloc[:, :2].apply(pd.to_numeric, errors="coerce").dropna(how="any")
    if coords.empty:
        raise ValueError("No numeric atom coordinates found.")
    out = pd.DataFrame(
        {
            "source_row": coords.index.to_numpy(dtype=int),
            "y": coords.iloc[:, 0].to_numpy(dtype=float),
            "x": coords.iloc[:, 1].to_numpy(dtype=float),
        }
    )
    out = out[np.isfinite(out["x"].values) & np.isfinite(out["y"].values)].copy()
    out = out.sort_values(["y", "x"], kind="mergesort").reset_index(drop=True)
    out.insert(0, "point_id", np.arange(len(out), dtype=int))
    return out


def median_nearest_neighbor_distance(pts_xy: np.ndarray) -> float:
    pts_xy = np.asarray(pts_xy, dtype=float)
    if len(pts_xy) < 2:
        return float("nan")
    distances, _ = cKDTree(pts_xy).query(pts_xy, k=2)
    nearest = np.asarray(distances[:, 1], dtype=float)
    nearest = nearest[np.isfinite(nearest) & (nearest > EPS)]
    if len(nearest) == 0:
        return float("nan")
    return float(np.median(nearest))


def filter_points_with_dbscan(
    points_df: pd.DataFrame,
    *,
    enabled: bool = DBSCAN_OUTLIER_FILTER,
    eps: Optional[float] = None,
    eps_factor: float = DBSCAN_EPS_FACTOR,
    min_samples: int = DBSCAN_MIN_SAMPLES,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    points = points_df.copy()
    points["original_point_id"] = points["point_id"].astype(int)
    meta: Dict[str, Any] = {
        "dbscan_enabled": bool(enabled),
        "dbscan_original_num_points": int(len(points)),
        "dbscan_removed_num_points": 0,
        "dbscan_kept_num_points": int(len(points)),
        "dbscan_eps": None,
        "dbscan_eps_factor": float(eps_factor),
        "dbscan_min_samples": int(min_samples),
        "dbscan_status": "disabled" if not enabled else "pending",
    }
    if not enabled:
        return (points, meta)
    min_samples = max(1, int(min_samples))
    if len(points) < max(4, min_samples):
        meta["dbscan_status"] = "skipped_too_few_points"
        return (points, meta)
    pts_xy = points[["x", "y"]].to_numpy(dtype=float)
    resolved_eps = (
        float(eps) if eps is not None else median_nearest_neighbor_distance(pts_xy) * float(eps_factor)
    )
    if not np.isfinite(resolved_eps) or resolved_eps <= EPS:
        meta["dbscan_status"] = "skipped_invalid_eps"
        return (points, meta)
    labels = DBSCAN(eps=resolved_eps, min_samples=min_samples).fit_predict(pts_xy)
    keep = labels >= 0
    kept_count = int(np.count_nonzero(keep))
    removed_count = int(len(points) - kept_count)
    meta.update(
        {
            "dbscan_eps": float(resolved_eps),
            "dbscan_removed_num_points": removed_count,
            "dbscan_kept_num_points": kept_count,
            "dbscan_num_clusters": int(len(set(labels.tolist()) - {-1})),
            "dbscan_removed_source_rows": points.loc[~keep, "source_row"].astype(int).tolist(),
        }
    )
    points["dbscan_label"] = labels.astype(int)
    if removed_count == 0:
        meta["dbscan_status"] = "kept_all"
        return (points, meta)
    if kept_count < max(4, min_samples):
        meta["dbscan_status"] = "skipped_filter_would_remove_too_many_points"
        meta["dbscan_removed_num_points"] = 0
        meta["dbscan_kept_num_points"] = int(len(points))
        return (points, meta)
    filtered = points.loc[keep].copy().reset_index(drop=True)
    filtered["point_id"] = np.arange(len(filtered), dtype=int)
    meta["dbscan_status"] = "filtered"
    return (filtered, meta)


def unit_vector(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    if n < EPS:
        return np.array([1.0, 0.0], dtype=float)
    return v / n


def principal_axis_from_points(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=float)
    if len(points) < 2:
        return np.array([1.0, 0.0], dtype=float)
    centered = points - np.mean(points, axis=0)
    try:
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
        return canonical_axis(vh[0])
    except Exception:
        return canonical_axis(points[-1] - points[0])


def directed_angle_to_tangent_deg(v: np.ndarray, tangent: np.ndarray) -> float:
    v_unit = unit_vector(v)
    t_unit = unit_vector(tangent)
    if float(np.linalg.norm(v)) < EPS or float(np.linalg.norm(tangent)) < EPS:
        return np.nan
    dot = float(np.dot(t_unit, v_unit))
    cross = float(t_unit[0] * v_unit[1] - t_unit[1] * v_unit[0])
    return float(np.degrees(np.arctan2(cross, dot)))


def directed_angle_sign(angle_deg: float) -> int:
    if not np.isfinite(angle_deg) or abs(float(angle_deg)) <= LAYER_DIRECTION_SIGN_EPS_DEG:
        return 0
    return 1 if float(angle_deg) > 0 else -1


def validate_target_quad_angle(target_quad_angle_deg: float) -> float:
    out = float(target_quad_angle_deg)
    if not np.isfinite(out) or out <= 0.0 or out >= 180.0:
        raise ValueError("target_quad_angle_deg must be between 0 and 180 degrees.")
    return out


def estimate_nn_spacing(pts_xy: np.ndarray) -> float:
    spacing = median_nearest_neighbor_distance(pts_xy)
    return spacing if np.isfinite(spacing) else 1.0


def build_layers_by_projection_dbscan(
    pts_xy: np.ndarray,
    *,
    candidate_tangents: Optional[Sequence[np.ndarray]] = None,
    source_prefix: str = "projection_dbscan",
) -> Tuple[List[dict], np.ndarray, np.ndarray, str]:
    pts_xy = np.asarray(pts_xy, dtype=float)
    nn = estimate_nn_spacing(pts_xy)
    if candidate_tangents is None:
        max_candidates = 8 if len(pts_xy) > 1000 else 18
        tangent_candidates = candidate_tangents_from_pair_vectors(pts_xy, max_candidates=max_candidates)
    else:
        tangent_candidates = [
            canonical_axis(np.asarray(tangent, dtype=float)) for tangent in candidate_tangents
        ]
    if not tangent_candidates:
        tangent_candidates = [principal_axis_from_points(pts_xy)]
    best = None
    for tangent in tangent_candidates:
        tangent = canonical_axis(tangent)
        support_count, support_weight = direction_support_score(pts_xy, tangent, nn)
        angle = float(np.mod(np.degrees(np.arctan2(tangent[1], tangent[0])), 180.0))
        for eps_factor in LAYER_PROJECTION_DBSCAN_EPS_FACTORS:
            groups, dbscan_meta = group_points_by_normal_projection_dbscan(
                pts_xy, tangent, nn, float(eps_factor)
            )
            groups = split_groups_into_directional_chains(pts_xy, groups, tangent, nn)
            layers, fixed_tangent, fixed_normal = make_layers_from_groups_with_tangent(
                pts_xy,
                groups,
                tangent,
                source=f"{source_prefix}_angle_{angle:.2f}_eps_{float(dbscan_meta['layer_projection_dbscan_eps']):.3f}_fac_{float(eps_factor):.2f}",
            )
            score = projection_layer_score(layers)
            key = (
                support_count,
                support_weight,
                score,
                -int(dbscan_meta["layer_projection_dbscan_noise_points"]),
                -float(dbscan_meta["layer_projection_dbscan_eps"]),
            )
            if best is None or key > best[0]:
                best = (
                    key,
                    layers,
                    fixed_tangent,
                    fixed_normal,
                    angle,
                    dbscan_meta,
                    support_count,
                    support_weight,
                )
    fallback_tangent = tangent_candidates[0]
    fallback_normal = _upward_normal(fallback_tangent)
    if best is None or len(best[1]) < 2:
        return ([], fallback_tangent, fallback_normal, f"{source_prefix}_no_valid_layers")
    _, layers, tangent, normal, angle, dbscan_meta, support_count, support_weight = best
    return (
        layers,
        tangent,
        normal,
        f"{source_prefix}_normal_projection_dbscan_angle_{float(angle):.2f}_eps_{float(dbscan_meta['layer_projection_dbscan_eps']):.3f}_fac_{float(dbscan_meta['layer_projection_dbscan_eps_factor']):.2f}_clusters_{int(dbscan_meta['layer_projection_dbscan_num_clusters'])}_noise_{int(dbscan_meta['layer_projection_dbscan_noise_points'])}_support_{int(support_count)}_{float(support_weight):.3f}",
    )


def make_layers_from_groups_with_tangent(
    pts_xy: np.ndarray, groups: Sequence[Sequence[int]], tangent: np.ndarray, source: str
) -> Tuple[List[dict], np.ndarray, np.ndarray]:
    tangent = canonical_axis(tangent)
    normal = _upward_normal(tangent)
    layers = [
        _layer_record(pts_xy, np.asarray(group, dtype=int), tangent, normal, source)
        for group in groups
        if len(group) >= 2
    ]
    return (relabel_layers_by_normal(layers, tangent), tangent, normal)


def make_single_layer_with_tangent(
    pts_xy: np.ndarray, indices: Sequence[int], tangent: np.ndarray, normal: np.ndarray, source: str
) -> dict:
    idx = np.asarray([int(x) for x in indices], dtype=int)
    if len(idx) < 2:
        raise ValueError("A layer must contain at least two points.")
    return _layer_record(pts_xy, np.unique(idx), tangent, normal, source)


def relabel_layers_by_normal(layers: List[dict], tangent: np.ndarray) -> List[dict]:
    layers.sort(key=lambda item: float(item["mean_n"]))
    for lid, layer in enumerate(layers):
        layer["layer_id"] = int(lid)
        layer["single_layer_direction_x"] = float(tangent[0])
        layer["single_layer_direction_y"] = float(tangent[1])
    return layers


def group_points_by_normal_projection_dbscan(
    pts_xy: np.ndarray,
    tangent: np.ndarray,
    atom_spacing: float,
    eps_factor: float,
    min_samples: int = LAYER_PROJECTION_DBSCAN_MIN_SAMPLES,
) -> Tuple[List[List[int]], Dict[str, object]]:
    pts_xy = np.asarray(pts_xy, dtype=float)
    if len(pts_xy) < 2:
        return (
            [],
            {
                "layer_projection_dbscan_eps": np.nan,
                "layer_projection_dbscan_eps_factor": float(eps_factor),
                "layer_projection_dbscan_min_samples": int(min_samples),
                "layer_projection_dbscan_noise_points": int(len(pts_xy)),
                "layer_projection_dbscan_num_clusters": 0,
            },
        )
    tangent = canonical_axis(tangent)
    normal = _upward_normal(tangent)
    spacing = max(float(atom_spacing), EPS)
    eps = max(float(eps_factor) * spacing, EPS)
    resolved_min_samples = min(max(1, int(min_samples)), int(len(pts_xy)))
    n = (pts_xy @ normal).reshape(-1, 1)
    labels = DBSCAN(eps=eps, min_samples=resolved_min_samples).fit_predict(n)
    raw_noise_points = int(np.sum(labels < 0))
    reassigned_noise_points = 0
    cluster_labels = sorted(set(labels.tolist()) - {-1})
    if raw_noise_points and cluster_labels:
        cluster_centers = np.asarray(
            [float(np.mean(n[labels == label])) for label in cluster_labels], dtype=float
        )
        max_assignment_distance = float(LAYER_PROJECTION_NOISE_ASSIGN_FACTOR * spacing)
        for point_id in np.flatnonzero(labels < 0):
            distances = np.abs(cluster_centers - float(n[int(point_id), 0]))
            nearest_pos = int(np.argmin(distances))
            if float(distances[nearest_pos]) <= max_assignment_distance:
                labels[int(point_id)] = int(cluster_labels[nearest_pos])
                reassigned_noise_points += 1
    groups: List[List[int]] = []
    for label in sorted(set(labels.tolist()) - {-1}, key=lambda item: float(np.mean(n[labels == item]))):
        group = np.flatnonzero(labels == int(label)).astype(int).tolist()
        if len(group) >= 2:
            groups.append(group)
    meta = {
        "layer_projection_dbscan_eps": float(eps),
        "layer_projection_dbscan_eps_factor": float(eps_factor),
        "layer_projection_dbscan_min_samples": int(resolved_min_samples),
        "layer_projection_dbscan_noise_points": int(np.sum(labels < 0)),
        "layer_projection_dbscan_raw_noise_points": int(raw_noise_points),
        "layer_projection_dbscan_reassigned_noise_points": int(reassigned_noise_points),
        "layer_projection_noise_assignment_max_distance": float(
            LAYER_PROJECTION_NOISE_ASSIGN_FACTOR * spacing
        ),
        "layer_projection_dbscan_num_clusters": int(len(set(labels.tolist()) - {-1})),
    }
    return (groups, meta)


def resolve_optional_positive_int(value: Optional[int], name: str) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a positive integer when provided.")
    out_float = float(value)
    if not np.isfinite(out_float) or not out_float.is_integer() or out_float < 1:
        raise ValueError(f"{name} must be a positive integer when provided.")
    return int(out_float)


def filter_layers_by_min_atom_count(
    layers: List[dict], min_layer_atoms: Optional[int]
) -> Tuple[List[dict], List[dict]]:
    if min_layer_atoms is None:
        return (layers, [])
    kept = []
    removed = []
    for layer in layers:
        num_atoms = int(len(layer["indices"]))
        if num_atoms >= int(min_layer_atoms):
            kept.append(layer)
            continue
        removed.append(
            {
                "old_layer_id": int(layer["layer_id"]),
                "num_points": num_atoms,
                "mean_n": float(layer["mean_n"]),
                "t_span": float(layer["t_span"]),
            }
        )
    for lid, layer in enumerate(kept):
        layer["layer_id"] = int(lid)
    return (kept, removed)


def split_group_into_directional_chains(
    pts_xy: np.ndarray, group: Sequence[int], tangent: np.ndarray, atom_spacing: float
) -> List[List[int]]:
    group = [int(x) for x in group]
    if len(group) < 2:
        return []
    tangent = canonical_axis(tangent)
    spacing = max(float(atom_spacing), EPS)
    order = sorted(group, key=lambda idx: float(pts_xy[int(idx)] @ tangent))
    chains: List[List[int]] = []

    def append_score(chain: Sequence[int], next_idx: int) -> Optional[float]:
        prev_idx = int(chain[-1])
        if float(np.dot(pts_xy[int(next_idx)] - pts_xy[prev_idx], tangent)) <= EPS:
            return None
        features = neighbor_edge_features(pts_xy[prev_idx], pts_xy[int(next_idx)], tangent, spacing)
        accepted, _ = same_layer_edge_decision(features)
        if not accepted:
            return None
        return float(
            features["neighbor_distance_ratio"]
            + features["neighbor_angle_deviation_deg"] / max(SAME_LAYER_MAX_ANGLE_DEVIATION_DEG, EPS)
        )

    for idx in order:
        best_chain = None
        best_score = np.inf
        candidate_chain_ids = sorted(
            range(len(chains)),
            key=lambda chain_id: float(np.dot(pts_xy[int(idx)] - pts_xy[int(chains[chain_id][-1])], tangent)),
        )[:8]
        for chain_id in candidate_chain_ids:
            chain = chains[chain_id]
            score = append_score(chain, idx)
            if score is None:
                continue
            if score < best_score:
                best_score = score
                best_chain = chain_id
        if best_chain is None:
            chains.append([int(idx)])
        else:
            chains[best_chain].append(int(idx))
    return [chain for chain in chains if len(chain) >= 2]


def split_groups_into_directional_chains(
    pts_xy: np.ndarray, groups: Sequence[Sequence[int]], tangent: np.ndarray, atom_spacing: float
) -> List[List[int]]:
    out: List[List[int]] = []
    for group in groups:
        out.extend(split_group_into_directional_chains(pts_xy, group, tangent, atom_spacing))
    return out


def angle_distance_deg(a: float, b: float) -> float:
    diff = abs(float(a) - float(b)) % 180.0
    return min(diff, 180.0 - diff)


def candidate_tangents_from_pair_vectors(pts_xy: np.ndarray, max_candidates: int = 18) -> List[np.ndarray]:
    pts_xy = np.asarray(pts_xy, dtype=float)
    candidates: List[float] = []
    pca = principal_axis_from_points(pts_xy)
    pca_angle = float(np.mod(np.degrees(np.arctan2(pca[1], pca[0])), 180.0))
    candidates.extend([pca_angle, float(np.mod(pca_angle + 90.0, 180.0))])
    if len(pts_xy) >= 2:
        tree = cKDTree(pts_xy)
        _, neighbor_indices = tree.query(pts_xy, k=min(7, len(pts_xy)))
        pairs = {
            tuple(sorted((int(point_id), int(neighbor_id))))
            for point_id, neighbors in enumerate(np.atleast_2d(neighbor_indices))
            for neighbor_id in np.atleast_1d(neighbors)[1:]
            if int(neighbor_id) != int(point_id)
        }
        angles = []
        weights = []
        for i, j in pairs:
            v = pts_xy[int(j)] - pts_xy[int(i)]
            dist = float(np.linalg.norm(v))
            if dist < EPS:
                continue
            angle = float(np.mod(np.degrees(np.arctan2(v[1], v[0])), 180.0))
            angles.append(angle)
            weights.append(1.0 / max(dist, EPS))
        if angles:
            angles_arr = np.asarray(angles, dtype=float)
            weights_arr = np.asarray(weights, dtype=float)
            bin_width = 2.5
            bins = np.arange(0.0, 180.0 + bin_width, bin_width)
            hist, edges = np.histogram(angles_arr, bins=bins, weights=weights_arr)
            peak_bins = np.argsort(hist)[::-1]
            for k in peak_bins:
                if hist[k] <= 0:
                    continue
                lo = edges[k]
                hi = edges[k + 1]
                mask = (angles_arr >= lo) & (angles_arr < hi)
                if not np.any(mask):
                    angle = 0.5 * (lo + hi)
                else:
                    theta = np.deg2rad(2.0 * angles_arr[mask])
                    w = weights_arr[mask]
                    mean_angle = 0.5 * np.degrees(
                        np.arctan2(np.sum(w * np.sin(theta)), np.sum(w * np.cos(theta)))
                    )
                    angle = float(np.mod(mean_angle, 180.0))
                if all((angle_distance_deg(angle, old) > 4.0 for old in candidates)):
                    candidates.append(angle)
                if len(candidates) >= max_candidates:
                    break
    out = []
    for angle in candidates:
        rad = math.radians(float(angle))
        out.append(canonical_axis(np.array([math.cos(rad), math.sin(rad)], dtype=float)))
    return out


def direction_support_score(
    pts_xy: np.ndarray, tangent: np.ndarray, atom_spacing: float
) -> Tuple[int, float]:
    pts_xy = np.asarray(pts_xy, dtype=float)
    if len(pts_xy) < 2:
        return (0, 0.0)
    tangent = canonical_axis(tangent)
    spacing = max(float(atom_spacing), EPS)
    tree = cKDTree(pts_xy)
    _, neighbor_indices = tree.query(pts_xy, k=min(7, len(pts_xy)))
    pairs = {
        tuple(sorted((int(point_id), int(neighbor_id))))
        for point_id, neighbors in enumerate(np.atleast_2d(neighbor_indices))
        for neighbor_id in np.atleast_1d(neighbors)[1:]
        if int(neighbor_id) != int(point_id)
    }
    count = 0
    weight = 0.0
    for i, j in pairs:
        features = neighbor_edge_features(pts_xy[int(i)], pts_xy[int(j)], tangent, spacing)
        accepted, _ = same_layer_edge_decision(features)
        if not accepted:
            continue
        count += 1
        distance_ratio = float(features["neighbor_distance_ratio"])
        angle_ratio = float(features["neighbor_angle_deviation_deg"]) / max(
            SAME_LAYER_MAX_ANGLE_DEVIATION_DEG, EPS
        )
        weight += 1.0 / max(distance_ratio + angle_ratio, EPS)
    return (int(count), float(weight))


def axis_angle_from_vector_deg(v: np.ndarray) -> float:
    v = np.asarray(v, dtype=float)
    if float(np.linalg.norm(v)) < EPS:
        return np.nan
    return float(np.mod(np.degrees(np.arctan2(v[1], v[0])), 180.0))


def axis_vector_from_angle_deg(angle: float) -> np.ndarray:
    rad = math.radians(float(angle))
    return canonical_axis(np.asarray([math.cos(rad), math.sin(rad)], dtype=float))


def axis_angle_mean_deg(angles: np.ndarray, weights: Optional[np.ndarray] = None) -> float:
    angles = np.asarray(angles, dtype=float)
    valid = np.isfinite(angles)
    if weights is None:
        weights_arr = np.ones(len(angles), dtype=float)
    else:
        weights_arr = np.asarray(weights, dtype=float)
        valid &= np.isfinite(weights_arr) & (weights_arr > 0)
    if not np.any(valid):
        return np.nan
    theta = np.deg2rad(2.0 * angles[valid])
    w = weights_arr[valid]
    s = float(np.sum(w * np.sin(theta)))
    c = float(np.sum(w * np.cos(theta)))
    if abs(s) <= EPS and abs(c) <= EPS:
        return float(np.mod(np.mean(angles[valid]), 180.0))
    return float(np.mod(0.5 * np.degrees(np.arctan2(s, c)), 180.0))


def nearest_neighbor_axis_angles(pts_xy: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    pts_xy = np.asarray(pts_xy, dtype=float)
    n_points = len(pts_xy)
    angles = np.full(n_points, np.nan, dtype=float)
    weights = np.zeros(n_points, dtype=float)
    if n_points < 2:
        return (angles, weights)
    dists, indices = cKDTree(pts_xy).query(pts_xy, k=2)
    for point_id in range(n_points):
        dist = float(dists[point_id, 1])
        neighbor_id = int(indices[point_id, 1])
        if not np.isfinite(dist) or dist <= EPS or neighbor_id < 0 or (neighbor_id >= n_points):
            continue
        angles[point_id] = axis_angle_from_vector_deg(pts_xy[neighbor_id] - pts_xy[point_id])
        weights[point_id] = 1.0 / max(dist, EPS)
    return (angles, weights)


def classify_points_by_nearest_neighbor_axis(pts_xy: np.ndarray) -> Optional[dict]:
    angles, angle_weights = nearest_neighbor_axis_angles(pts_xy)
    valid = np.isfinite(angles)
    valid_count = int(np.sum(valid))
    if valid_count < LOCAL_DIRECTION_CLASS_MIN_POINTS:
        return None
    valid_angles = angles[valid]
    valid_weights = angle_weights[valid]
    valid_indices = np.flatnonzero(valid)
    doubled = np.deg2rad(2.0 * valid_angles)
    features = np.column_stack([np.cos(doubled), np.sin(doubled)])
    eps = 2.0 * math.sin(math.radians(float(ORIENTATION_DBSCAN_TOLERANCE_DEG)))
    min_samples = min(
        valid_count,
        max(
            int(LOCAL_DIRECTION_CLASS_MIN_POINTS),
            int(math.ceil(float(ORIENTATION_DBSCAN_MIN_FRACTION_FOR_CORE) * valid_count)),
        ),
    )
    raw_labels = np.asarray(DBSCAN(eps=eps, min_samples=min_samples).fit_predict(features), dtype=int)
    groups = []
    for raw_label in sorted(set(raw_labels.tolist()) - {-1}):
        indices = np.flatnonzero(raw_labels == int(raw_label))
        groups.append(
            {
                "raw_label": int(raw_label),
                "indices": indices,
                "center": axis_angle_mean_deg(valid_angles[indices], valid_weights[indices]),
            }
        )
    if not groups:
        groups = [
            {
                "raw_label": 0,
                "indices": np.arange(valid_count, dtype=int),
                "center": axis_angle_mean_deg(valid_angles, valid_weights),
            }
        ]
    groups.sort(key=lambda item: len(item["indices"]), reverse=True)
    min_class_count = max(
        int(LOCAL_DIRECTION_CLASS_MIN_POINTS),
        int(math.ceil(float(LOCAL_DIRECTION_CLASS_MIN_FRACTION) * valid_count)),
    )
    retained = [group for group in groups if len(group["indices"]) >= min_class_count]
    fallback_to_dominant = not retained
    if fallback_to_dominant:
        retained = groups[:1]
    retained = retained[: int(LOCAL_DIRECTION_CLASS_MAX_CLASSES)]
    retained.sort(key=lambda item: float(item["center"]))
    centers = np.asarray([float(item["center"]) for item in retained], dtype=float)
    pairwise_distances = []
    for i in range(len(centers)):
        for j in range(i + 1, len(centers)):
            pairwise_distances.append(angle_distance_deg(float(centers[i]), float(centers[j])))
    if pairwise_distances:
        min_separation = float(np.min(pairwise_distances))
        max_separation = float(np.max(pairwise_distances))
        if min_separation < LOCAL_DIRECTION_CLASS_MIN_SEPARATION_DEG:
            return None
    else:
        min_separation = 0.0
        max_separation = 0.0
    raw_cluster_counts = np.asarray([int(len(item["indices"])) for item in retained], dtype=int)
    raw_cluster_fractions = raw_cluster_counts.astype(float) / float(max(1, len(pts_xy)))
    angular_labels = np.full(len(pts_xy), -1, dtype=int)
    for point_id, angle in zip(valid_indices, valid_angles):
        distances = [angle_distance_deg(float(angle), center) for center in centers]
        angular_labels[int(point_id)] = int(np.argmin(distances))
    seed_labels = np.full(len(pts_xy), -1, dtype=int)
    for class_id, group in enumerate(retained):
        seed_point_ids = valid_indices[np.asarray(group["indices"], dtype=int)]
        seed_labels[seed_point_ids] = int(class_id)
    pts_xy = np.asarray(pts_xy, dtype=float)
    spatial_partition_applied = bool(len(centers) > 1)
    spatial_training_points = int(np.sum(seed_labels >= 0))
    spatial_training_agreement = 1.0
    angular_spatial_agreement = 1.0
    svm_support_vectors: List[int] = []
    svm_boundary_coefficients: List[List[float]] = []
    if spatial_partition_applied:
        seed_mask = seed_labels >= 0
        seed_classes = np.unique(seed_labels[seed_mask])
        if spatial_training_points < 2 * LOCAL_DIRECTION_CLASS_MIN_POINTS or len(seed_classes) != len(
            centers
        ):
            return None
        coordinate_center = np.mean(pts_xy, axis=0)
        coordinate_scale = np.std(pts_xy, axis=0)
        coordinate_scale = np.where(coordinate_scale > EPS, coordinate_scale, 1.0)
        standardized_xy = (pts_xy - coordinate_center) / coordinate_scale
        spatial_classifier = SVC(
            C=float(ORIENTATION_LINEAR_SVM_C),
            kernel="linear",
            class_weight="balanced",
            decision_function_shape="ovo",
            random_state=42,
        )
        spatial_classifier.fit(standardized_xy[seed_mask], seed_labels[seed_mask])
        labels = np.asarray(spatial_classifier.predict(standardized_xy), dtype=int)
        seed_predictions = labels[seed_mask]
        spatial_training_agreement = float(np.mean(seed_predictions == seed_labels[seed_mask]))
        angular_mask = angular_labels >= 0
        angular_spatial_agreement = float(np.mean(labels[angular_mask] == angular_labels[angular_mask]))
        svm_support_vectors = [int(value) for value in np.asarray(spatial_classifier.n_support_, dtype=int)]
        coef_standardized = np.asarray(spatial_classifier.coef_, dtype=float)
        intercept_standardized = np.asarray(spatial_classifier.intercept_, dtype=float)
        coef_original = coef_standardized / coordinate_scale.reshape(1, -1)
        intercept_original = intercept_standardized - np.sum(
            coef_standardized * (coordinate_center / coordinate_scale).reshape(1, -1), axis=1
        )
        svm_boundary_coefficients = [
            [float(row[0]), float(row[1]), float(intercept)]
            for row, intercept in zip(coef_original, intercept_original)
        ]
    else:
        labels = np.zeros(len(pts_xy), dtype=int)
    total_points = max(1, int(len(pts_xy)))
    counts = np.asarray([int(np.sum(labels == class_id)) for class_id in range(len(centers))])
    if np.any(counts < LOCAL_DIRECTION_CLASS_MIN_POINTS):
        return None
    fractions = counts.astype(float) / float(total_points)
    return {
        "labels": labels,
        "angular_labels": angular_labels,
        "orientation_seed_labels": seed_labels,
        "centers": centers,
        "counts": counts,
        "fractions": fractions,
        "raw_cluster_counts": raw_cluster_counts,
        "raw_cluster_fractions": raw_cluster_fractions,
        "direction_fraction_threshold": float(LOCAL_DIRECTION_CLASS_MIN_FRACTION),
        "fallback_to_dominant_direction": bool(fallback_to_dominant),
        "separation_deg": float(min_separation),
        "min_separation_deg": float(min_separation),
        "max_separation_deg": float(max_separation),
        "angle_source": "axial_angle_dbscan_then_linear_spatial_svm",
        "direction_cluster_feature": "cosine_sine_of_double_nearest_neighbor_axis_angle",
        "direction_class_assignment_policy": "axial-angle DBSCAN determines retained orientation families; a linear-kernel SVM fitted to their supported points partitions the coordinate field, and each spatial region uses one fixed layer direction",
        "num_classes": int(len(centers)),
        "orientation_dbscan_eps": float(eps),
        "orientation_dbscan_tolerance_deg": float(ORIENTATION_DBSCAN_TOLERANCE_DEG),
        "orientation_dbscan_min_samples": int(min_samples),
        "orientation_dbscan_noise_fraction": float(np.mean(raw_labels < 0)),
        "orientation_dbscan_raw_clusters": int(len(groups)),
        "orientation_dbscan_retained_clusters": int(len(retained)),
        "orientation_spatial_partition_applied": bool(spatial_partition_applied),
        "orientation_spatial_classifier": "linear_svm" if spatial_partition_applied else "single_orientation",
        "orientation_spatial_svm_c": float(ORIENTATION_LINEAR_SVM_C),
        "orientation_spatial_svm_training_points": int(spatial_training_points),
        "orientation_spatial_svm_training_agreement": float(spatial_training_agreement),
        "orientation_angle_spatial_agreement": float(angular_spatial_agreement),
        "orientation_spatial_svm_support_vectors_per_class": svm_support_vectors,
        "orientation_spatial_svm_boundary_coefficients_xyb": svm_boundary_coefficients,
    }


def projection_layer_score(layers: List[dict]) -> Tuple[int, int, int, float, float, float]:
    if len(layers) < 2:
        return (-1, -1, -1, -1, -np.inf, -np.inf, -np.inf)
    lengths = np.asarray([len(layer["indices"]) for layer in layers], dtype=float)
    quad_capacity = int(
        sum((max(0, min(len(a["indices"]), len(b["indices"])) - 1) for a, b in zip(layers[:-1], layers[1:])))
    )
    total_points = int(np.sum(lengths))
    num_layers = int(len(layers))
    median_length = float(np.median(lengths)) if len(lengths) else 0.0
    p75_length = float(np.percentile(lengths, 75)) if len(lengths) else 0.0
    total_span = float(sum((layer["t_span"] for layer in layers)))
    jitter = float(sum((layer["std_n"] for layer in layers)))
    return (
        total_points,
        int(median_length),
        int(p75_length),
        -num_layers,
        quad_capacity,
        total_span,
        -jitter,
    )


def layer_unique_point_count(layers: Sequence[Mapping[str, object]]) -> int:
    return len(
        {int(point_id) for layer in layers for point_id in np.asarray(layer.get("indices", []), dtype=int)}
    )


def build_global_layers_for_direction(
    pts_xy: np.ndarray, angle_deg: float
) -> Tuple[List[dict], np.ndarray, np.ndarray, str]:
    tangent = axis_vector_from_angle_deg(float(angle_deg))
    return build_layers_by_projection_dbscan(
        pts_xy, candidate_tangents=[tangent], source_prefix="dominant_direction_global"
    )


def _orientation_metadata(source, *, required_dbscan=False):
    return {
        key: type(default)(
            source[key]
            if required_dbscan and key.startswith("orientation_dbscan_")
            else source.get(key, default)
        )
        for key, default in _ORIENTATION_DEFAULTS.items()
    }


def annotate_direction_class_layer(layer: dict, classification: Mapping[str, Any]) -> None:
    layer.update(
        {key: cast(classification[source]) for key, (source, cast) in _DIRECTION_CLASS_FIELDS.items()}
    )
    layer.update(_orientation_metadata(classification, required_dbscan=True))


def build_layers_by_local_direction_classes(
    pts_xy: np.ndarray, *, classification: Optional[Mapping[str, Any]] = None
) -> Optional[Tuple[List[dict], np.ndarray, np.ndarray, str]]:
    if classification is None:
        classification = classify_points_by_nearest_neighbor_axis(pts_xy)
    if classification is None:
        return None
    labels = np.asarray(classification["labels"], dtype=int)
    centers = np.asarray(classification["centers"], dtype=float)
    counts = np.asarray(classification["counts"], dtype=int)
    fractions = np.asarray(classification["fractions"], dtype=float)
    raw_cluster_fractions = np.asarray(classification["raw_cluster_fractions"], dtype=float)
    class_candidates: List[dict] = []
    dominant_class = int(np.argmax(counts))
    dominant_tangent = axis_vector_from_angle_deg(float(centers[dominant_class]))
    dominant_normal = _upward_normal(dominant_tangent)
    for class_id in range(len(centers)):
        original_indices = np.flatnonzero(labels == class_id)
        if len(original_indices) < LOCAL_DIRECTION_CLASS_MIN_POINTS:
            continue
        class_tangent = axis_vector_from_angle_deg(float(centers[class_id]))
        layers, fixed_tangent, fixed_normal, method = build_layers_by_projection_dbscan(
            pts_xy[original_indices],
            candidate_tangents=[class_tangent],
            source_prefix=f"local_direction_class_{class_id}",
        )
        if len(layers) < 2:
            continue
        prepared_layers: List[dict] = []
        for layer in layers:
            local_indices = np.asarray(layer["indices"], dtype=int)
            remapped_indices = original_indices[local_indices]
            layer.update(_layer_geometry(pts_xy, remapped_indices, fixed_tangent, fixed_normal))
            layer["direction_class"] = int(class_id)
            layer["direction_class_angle_deg"] = float(centers[class_id])
            layer["direction_class_num_points"] = int(len(original_indices))
            layer["direction_class_fraction"] = float(fractions[class_id])
            layer["direction_class_raw_fraction"] = float(raw_cluster_fractions[class_id])
            annotate_direction_class_layer(layer, classification)
            layer["single_layer_direction_x"] = float(fixed_tangent[0])
            layer["single_layer_direction_y"] = float(fixed_tangent[1])
            layer["layer_source"] = f"{layer.get('layer_source', method)}_points_{len(original_indices)}"
            prepared_layers.append(layer)
        layered_count = layer_unique_point_count(prepared_layers)
        layered_fraction = float(layered_count / max(1, len(pts_xy)))
        for layer in prepared_layers:
            layer["direction_class_layered_num_points"] = int(layered_count)
            layer["direction_class_layered_fraction"] = float(layered_fraction)
            layer["direction_class_filter_min_fraction"] = float(LOCAL_DIRECTION_CLASS_MIN_FRACTION)
            layer["direction_class_filter_status"] = "kept"
        class_candidates.append(
            {
                "class_id": int(class_id),
                "angle": float(centers[class_id]),
                "layers": prepared_layers,
                "tangent": fixed_tangent,
                "normal": fixed_normal,
                "num_angle_points": int(len(original_indices)),
                "angle_fraction": float(fractions[class_id]),
                "raw_fraction": float(raw_cluster_fractions[class_id]),
                "layered_count": int(layered_count),
                "layered_fraction": float(layered_fraction),
                "num_layers": int(len(prepared_layers)),
            }
        )
    if not class_candidates:
        return None
    class_candidates.sort(
        key=lambda item: (
            float(item["layered_fraction"]),
            int(item["layered_count"]),
            float(item["angle_fraction"]),
        ),
        reverse=True,
    )
    kept_candidates = class_candidates

    def candidate_summary(candidate: Mapping[str, object]) -> str:
        return f"class{int(candidate['class_id'])}_angle_{float(candidate['angle']):.2f}_angle_points_{int(candidate['num_angle_points'])}_angle_frac_{float(candidate['angle_fraction']):.3f}_layer_points_{int(candidate['layered_count'])}_layer_frac_{float(candidate['layered_fraction']):.3f}_layers_{int(candidate['num_layers'])}"

    kept_summaries = [candidate_summary(candidate) for candidate in kept_candidates]
    if len(kept_candidates) < 2:
        dominant_candidate = class_candidates[0]
        global_layers, global_tangent, global_normal, global_method = build_global_layers_for_direction(
            pts_xy, float(dominant_candidate["angle"])
        )
        if len(global_layers) < 2:
            return None
        global_layered_count = layer_unique_point_count(global_layers)
        global_layered_fraction = float(global_layered_count / max(1, len(pts_xy)))
        for layer in global_layers:
            layer["direction_class"] = int(dominant_candidate["class_id"])
            layer["direction_class_angle_deg"] = float(dominant_candidate["angle"])
            layer["direction_class_num_points"] = int(dominant_candidate["num_angle_points"])
            layer["direction_class_fraction"] = float(dominant_candidate["angle_fraction"])
            layer["direction_class_raw_fraction"] = float(dominant_candidate["raw_fraction"])
            annotate_direction_class_layer(layer, classification)
            layer["direction_class_layered_num_points"] = int(global_layered_count)
            layer["direction_class_layered_fraction"] = float(global_layered_fraction)
            layer["direction_class_filter_min_fraction"] = float(LOCAL_DIRECTION_CLASS_MIN_FRACTION)
            layer["direction_class_filter_status"] = "dominant_global_fallback"
        method = f"axial_angle_dbscan_linear_svm_spatial_regions_dominant_global_classes_{int(classification['num_classes'])}_sep_{float(classification['min_separation_deg']):.2f}_all_angle_classes_min_frac_{float(LOCAL_DIRECTION_CLASS_MIN_FRACTION):.2f}_dominant_class{int(dominant_candidate['class_id'])}_angle_{float(dominant_candidate['angle']):.2f}_global_layers_{len(global_layers)}_{global_method}_kept_{('_'.join(kept_summaries) if kept_summaries else 'none')}"
        return (global_layers, global_tangent, global_normal, method)
    class_layers = []
    for candidate in kept_candidates:
        class_layers.extend(candidate["layers"])
    class_layers.sort(key=lambda item: (int(item.get("direction_class", 0)), float(item["mean_n"])))
    for layer_id, layer in enumerate(class_layers):
        layer["layer_id"] = int(layer_id)
    method = f"axial_angle_dbscan_linear_svm_spatial_regions_classes_{int(classification['num_classes'])}_sep_{float(classification['min_separation_deg']):.2f}_all_angle_classes_min_frac_{float(classification['direction_fraction_threshold']):.2f}_fallback_{int(bool(classification['fallback_to_dominant_direction']))}_kept_{'_'.join(kept_summaries)}"
    return (class_layers, dominant_tangent, dominant_normal, method)


def build_atomic_layers(
    pts_xy: np.ndarray, *, use_multi_orientation: bool = USE_MULTI_ORIENTATION
) -> Tuple[List[dict], np.ndarray, np.ndarray, str]:
    if not isinstance(use_multi_orientation, (bool, np.bool_)):
        raise ValueError("use_multi_orientation must be a boolean.")
    classification = classify_points_by_nearest_neighbor_axis(pts_xy)
    spatially_coherent_orientation_regions = bool(
        classification is not None
        and (
            int(classification["num_classes"]) == 1
            or float(classification.get("orientation_spatial_svm_training_agreement", 0.0))
            >= ORIENTATION_SPATIAL_MIN_TRAINING_AGREEMENT
        )
    )
    use_direction_class_builder = bool(
        classification is not None
        and spatially_coherent_orientation_regions
        and (bool(use_multi_orientation) or int(classification["num_classes"]) == 1)
    )
    if use_direction_class_builder:
        class_result = build_layers_by_local_direction_classes(pts_xy, classification=classification)
        if class_result is not None:
            return class_result
    return build_layers_by_projection_dbscan(pts_xy)


def layer_direction_class(layer: Mapping[str, object]) -> Optional[int]:
    value = layer.get("direction_class", None)
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def annotate_half_layers(layers: List[dict]) -> List[dict]:
    for layer in layers:
        layer["is_half_layer"] = False
    grouped: Dict[Optional[int], List[dict]] = {}
    for layer in layers:
        grouped.setdefault(layer_direction_class(layer), []).append(layer)
    for group in grouped.values():
        group.sort(key=lambda item: float(item["mean_n"]))
        for k in range(1, len(group) - 1):
            prev_layer = group[k - 1]
            cur_layer = group[k]
            next_layer = group[k + 1]
            cur_count = len(cur_layer["indices"])
            neighbor_count = min(len(prev_layer["indices"]), len(next_layer["indices"]))
            cur_span = float(cur_layer["t_span"])
            neighbor_span = min(float(prev_layer["t_span"]), float(next_layer["t_span"]))
            if cur_count < neighbor_count or cur_span < neighbor_span:
                cur_layer["is_half_layer"] = True
    return layers


def annotate_layer_continuity(
    pts_xy: np.ndarray, layers: List[dict], atom_spacing: float
) -> List[dict]:
    for layer in layers:
        tangent = _layer_vector(layer)
        indices = np.asarray(layer.get("indices", []), dtype=int)
        continuity_flags = []
        for first, second in zip(indices[:-1], indices[1:]):
            features = neighbor_edge_features(
                pts_xy[first], pts_xy[second], tangent, atom_spacing
            )
            accepted, _ = same_layer_edge_decision(features)
            continuity_flags.append(bool(accepted))
        layer["layer_continuity_all_edges_accepted"] = bool(
            len(continuity_flags) == max(0, len(indices) - 1) and all(continuity_flags)
        )
        layer["layer_continuity_max_distance_ratio"] = float(SAME_LAYER_MAX_DISTANCE_RATIO)
        layer["layer_continuity_max_angle_deviation_deg"] = float(SAME_LAYER_MAX_ANGLE_DEVIATION_DEG)
    return layers


def enforce_final_layer_continuity(
    pts_xy: np.ndarray, layers: List[dict], atom_spacing: float
) -> Tuple[List[dict], List[dict], List[int]]:
    rebuilt_layers: List[dict] = []
    audit_rows: List[dict] = []
    dropped_singletons: List[int] = []
    for layer in layers:
        tangent = _layer_tangent(layer)
        normal = _upward_normal(tangent)
        indices = sorted(
            (int(value) for value in layer.get("indices", [])),
            key=lambda point_id: float(pts_xy[point_id] @ tangent),
        )
        if not indices:
            continue
        segments = [[indices[0]]]
        rejected_edges = []
        for first, second in zip(indices[:-1], indices[1:]):
            features = neighbor_edge_features(
                pts_xy[first], pts_xy[second], tangent, atom_spacing
            )
            accepted, acceptance_reason = same_layer_edge_decision(features)
            if accepted:
                segments[-1].append(second)
            else:
                rejected_edges.append(
                    {
                        "first_point_id": int(first),
                        "second_point_id": int(second),
                        "reason": str(acceptance_reason),
                        **{key: float(value) for key, value in features.items()},
                    }
                )
                segments.append([second])
        kept_segments = 0
        for segment in segments:
            if len(segment) < 2:
                dropped_singletons.extend(segment)
                continue
            rebuilt = _rebuild_layer(
                pts_xy, np.asarray(segment, dtype=int), tangent, normal, layer, "final_layer_continuity"
            )
            rebuilt_layers.append(rebuilt)
            kept_segments += 1
        audit_rows.append(
            {
                "old_layer_id": int(layer.get("layer_id", -1)),
                "old_num_points": int(len(indices)),
                "num_rejected_edges": int(len(rejected_edges)),
                "num_kept_segments": int(kept_segments),
                "rejected_edges": rejected_edges,
            }
        )
    rebuilt_layers.sort(
        key=lambda item: (
            -1 if layer_direction_class(item) is None else int(layer_direction_class(item)),
            float(item["mean_n"]),
        )
    )
    for layer_id, layer in enumerate(rebuilt_layers):
        layer["layer_id"] = int(layer_id)
    return (rebuilt_layers, audit_rows, sorted(set(dropped_singletons)))


def count_candidate_rejection(counts: Optional[Dict[str, int]], *reasons: str) -> None:
    if counts is not None:
        for reason in ("total", *reasons):
            counts[reason] = int(counts.get(reason, 0)) + 1


def make_quad_record_from_indices(
    pts_xy: np.ndarray,
    indices: Sequence[int],
    layer_a_id: int,
    layer_b_id: int,
    topo_i: int,
    topo_j: int,
    topology_t_center: float,
    layer_tangent: np.ndarray,
    target_quad_angle_deg: float = 90.0,
    candidate_rejection_counts: Optional[Dict[str, int]] = None,
) -> Optional[dict]:
    idx = [int(x) for x in indices]
    if len(idx) != 4 or len(set(idx)) != 4:
        count_candidate_rejection(candidate_rejection_counts, "invalid_vertex_indices")
        return None
    order = layer_quad_order_indices(pts_xy[idx], np.asarray(layer_tangent, dtype=float))
    idx = [idx[int(position)] for position in order]
    qpts = np.asarray(pts_xy[idx], dtype=float)
    if qpts.shape != (4, 2):
        count_candidate_rejection(candidate_rejection_counts, "invalid_coordinate_shape")
        return None
    area = polygon_area_abs(qpts)
    if area <= EPS or not is_convex_quad(qpts):
        count_candidate_rejection(candidate_rejection_counts, "nonconvex_or_zero_area")
        return None
    lengths = quad_side_lengths(qpts)
    if np.any(~np.isfinite(lengths)) or np.any(lengths <= EPS):
        count_candidate_rejection(candidate_rejection_counts, "invalid_side_length")
        return None
    angles = quad_angles_deg(qpts)
    if angles is None or np.any(~np.isfinite(angles)):
        count_candidate_rejection(candidate_rejection_counts, "invalid_inner_angle")
        return None
    min_angle = float(np.min(angles))
    short_len = float(np.min(lengths))
    long_len = float(np.max(lengths))
    return {
        "pts": qpts,
        "indices": idx,
        "layer_a": int(layer_a_id),
        "layer_b": int(layer_b_id),
        "i": int(topo_i),
        "j": int(topo_j),
        "topology_t_center": float(topology_t_center),
        "rectangle_score": rectangle_score(qpts, target_quad_angle_deg, angles=angles),
        "min_angle_deg": min_angle,
        "long_len": long_len,
        "aspect": float(long_len / (short_len + EPS)),
        "area": float(area),
        "quad_vertex_order": LAYER_QUAD_VERTEX_ORDER,
        **{
            f"{name}_edge_length": float(np.linalg.norm(qpts[end] - qpts[start]))
            for name, start, end in (("top", 0, 1), ("right", 1, 2), ("bottom", 3, 2), ("left", 0, 3))
        },
    }


def sign_with_deadzone(value: float, deadzone: float = 1e-09) -> int:
    if value > deadzone:
        return 1
    if value < -deadzone:
        return -1
    return 0


def tilt_sign_from_shift(shift: float, typical_step: float) -> int:
    deadzone = NEAR_ORTHOGONAL_TILT_DEADZONE_FACTOR * max(float(typical_step), EPS)
    return sign_with_deadzone(float(shift), deadzone)


def cross2d(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def line_intersection(p0: np.ndarray, p1: np.ndarray, q0: np.ndarray, q1: np.ndarray) -> np.ndarray:
    r = p1 - p0
    s = q1 - q0
    denom = cross2d(r, s)
    if abs(denom) < EPS:
        return np.asarray(p1, dtype=float)
    t = cross2d(q0 - p0, s) / denom
    return p0 + t * r


def convex_polygon_intersection_area(poly_a: np.ndarray, poly_b: np.ndarray, tol: float = 1e-09) -> float:
    subject = [np.asarray(p, dtype=float) for p in np.asarray(poly_a, dtype=float)]
    clip = np.asarray(poly_b, dtype=float)
    if len(subject) < 3 or clip.ndim != 2 or len(clip) < 3:
        return 0.0
    orient = 1.0 if polygon_area_signed(clip) >= 0 else -1.0

    def inside(point: np.ndarray, edge_a: np.ndarray, edge_b: np.ndarray) -> bool:
        cross = cross2d(edge_b - edge_a, point - edge_a)
        return cross >= -tol if orient >= 0 else cross <= tol

    for i in range(len(clip)):
        edge_a = clip[i]
        edge_b = clip[(i + 1) % len(clip)]
        if not subject:
            return 0.0
        previous = subject[-1]
        output = []
        previous_inside = inside(previous, edge_a, edge_b)
        for current in subject:
            current_inside = inside(current, edge_a, edge_b)
            if current_inside:
                if not previous_inside:
                    output.append(line_intersection(previous, current, edge_a, edge_b))
                output.append(current)
            elif previous_inside:
                output.append(line_intersection(previous, current, edge_a, edge_b))
            previous = current
            previous_inside = current_inside
        subject = output
    if len(subject) < 3:
        return 0.0
    return polygon_area_abs(np.asarray(subject, dtype=float))


def quad_overlap_area(q1: dict, q2: dict) -> float:
    p1 = np.asarray(q1["pts"], dtype=float)
    p2 = np.asarray(q2["pts"], dtype=float)
    min1 = np.min(p1, axis=0)
    max1 = np.max(p1, axis=0)
    min2 = np.min(p2, axis=0)
    max2 = np.max(p2, axis=0)
    if np.any(max1 <= min2 + 1e-09) or np.any(max2 <= min1 + 1e-09):
        return 0.0
    overlap = convex_polygon_intersection_area(p1, p2)
    if overlap <= 0:
        return 0.0
    area1 = float(q1.get("area", polygon_area_abs(p1)))
    area2 = float(q2.get("area", polygon_area_abs(p2)))
    threshold = max(OVERLAP_AREA_ABS_TOL, OVERLAP_AREA_REL_TOL * max(min(area1, area2), 1.0))
    return float(overlap) if overlap > threshold else 0.0


def quad_overlap_quality_key(q: dict) -> Tuple[float, float, float, float, float]:
    values = (
        float(q.get(key, np.inf))
        for key in ("rectangle_score", "aspect", "long_len", "area", "topology_t_center")
    )
    return tuple(value if np.isfinite(value) else np.inf for value in values)


def remove_overlapping_quads(quads: List[dict]) -> Tuple[List[dict], List[dict]]:
    if len(quads) <= 1:
        return (quads, [])
    ranked = sorted(enumerate(quads), key=lambda item: (quad_overlap_quality_key(item[1]), int(item[0])))
    kept: List[dict] = []
    removed: List[dict] = []
    box_scales = []
    for q in quads:
        points = np.asarray(q["pts"], dtype=float)
        span = np.max(points, axis=0) - np.min(points, axis=0)
        finite_span = span[np.isfinite(span) & (span > EPS)]
        if len(finite_span):
            box_scales.append(float(np.max(finite_span)))
    cell_size = max(2.0 * (float(np.median(box_scales)) if box_scales else 1.0), EPS)
    spatial = _QuadSpatialIndex(cell_size)
    for original_pos, q in ranked:
        conflict = None
        conflict_area = 0.0
        for kept_q in spatial.neighbors(q):
            overlap = quad_overlap_area(q, kept_q)
            if overlap > 0.0:
                conflict = kept_q
                conflict_area = float(overlap)
                break
        if conflict is None:
            kept.append(q)
            spatial.add(q)
            continue
        q_removed = dict(q)
        q_removed["removed_reason"] = "overlaps_other_quad"
        q_removed["overlap_area"] = float(conflict_area)
        q_removed["overlap_with_quad_id"] = int(conflict.get("quad_id", -1))
        q_removed["overlap_original_order"] = int(original_pos)
        removed.append(q_removed)
    _sort_and_number_quads(kept)
    return (kept, removed)


def remove_nonmanifold_cross_layer_fans(
    quads: Sequence[dict], pts_xy: np.ndarray
) -> Tuple[List[dict], dict]:
    """Remove cells that create one-to-many cross-layer correspondences.

    A valid quadrilateral strip may reuse one complete cross-layer edge in two
    adjacent cells, but one atom-column vertex must not fan out to two different
    vertices on the same side of the recovered layers.  Such fan-outs produce
    visually plausible yet topologically non-manifold cells near layer endings
    and slip discontinuities.  The shortest observed correspondence is retained;
    every cell using a competing edge is conservatively excluded.  Empty cells
    are preferable to inventing a unique correspondence where the image does not
    support one.
    """
    points = np.asarray(pts_xy, dtype=float)
    edge_to_quads: Dict[Tuple[int, int], set[int]] = {}
    assignments: Dict[Tuple[int, str], set[int]] = {}

    for quad_position, q in enumerate(quads):
        indices = [int(value) for value in q.get("indices", [])]
        if len(indices) != 4:
            continue
        # Vertex order is top-left, top-right, bottom-right, bottom-left.
        for top_id, bottom_id in ((indices[0], indices[3]), (indices[1], indices[2])):
            edge = tuple(sorted((top_id, bottom_id)))
            edge_to_quads.setdefault(edge, set()).add(int(quad_position))
            assignments.setdefault((top_id, "bottom"), set()).add(bottom_id)
            assignments.setdefault((bottom_id, "top"), set()).add(top_id)

    rejected_edges: set[Tuple[int, int]] = set()
    fan_records: List[dict] = []
    for (point_id, side), neighbor_ids in sorted(assignments.items()):
        if len(neighbor_ids) <= 1:
            continue
        point = points[int(point_id)]
        ranked = sorted(
            (
                float(np.linalg.norm(points[int(neighbor_id)] - point)),
                int(neighbor_id),
            )
            for neighbor_id in neighbor_ids
        )
        kept_distance, kept_neighbor = ranked[0]
        rejected_neighbors = [neighbor_id for _distance, neighbor_id in ranked[1:]]
        local_rejected_edges = {
            tuple(sorted((int(point_id), int(neighbor_id))))
            for neighbor_id in rejected_neighbors
        }
        rejected_edges.update(local_rejected_edges)
        fan_records.append(
            {
                "point_id": int(point_id),
                "side": str(side),
                "kept_neighbor_id": int(kept_neighbor),
                "kept_distance": float(kept_distance),
                "candidate_neighbor_ids": [int(neighbor_id) for _distance, neighbor_id in ranked],
                "candidate_distances": [float(distance) for distance, _neighbor_id in ranked],
                "rejected_neighbor_ids": [int(value) for value in rejected_neighbors],
            }
        )

    rejected_quad_positions = sorted(
        {
            int(quad_position)
            for edge in rejected_edges
            for quad_position in edge_to_quads.get(edge, set())
        }
    )
    rejected_positions = set(rejected_quad_positions)
    kept = [dict(q) for pos, q in enumerate(quads) if pos not in rejected_positions]
    removed = []
    for pos in rejected_quad_positions:
        q = dict(quads[pos])
        indices = [int(value) for value in q.get("indices", [])]
        cross_edges = {
            tuple(sorted(edge))
            for edge in ((indices[0], indices[3]), (indices[1], indices[2]))
        }
        q["removed_reason"] = "nonmanifold_cross_layer_fan"
        q["rejected_cross_layer_edges"] = [
            [int(a), int(b)] for a, b in sorted(cross_edges.intersection(rejected_edges))
        ]
        removed.append(q)

    return kept, {
        "rule": "one_to_one_cross_layer_correspondence_per_side",
        "selection": "shortest_observed_cross_layer_edge",
        "num_fan_vertices": int(len(fan_records)),
        "num_rejected_cross_layer_edges": int(len(rejected_edges)),
        "num_removed_quads": int(len(removed)),
        "fan_vertices": fan_records,
        "removed_quads": removed,
    }


def triangular_mesh_gaps(
    quads: Sequence[Mapping[str, object]], pts_xy: np.ndarray, atom_spacing: float,
    layer_edges=None,
) -> List[dict]:
    """Return three-edge mesh cycles that are not faces of a quadrilateral.

    A one-cell correspondence shift produces a three-edge hole even when every
    individual quadrilateral is geometrically valid.  Detecting the cycle from
    mesh topology is more reproducible than inferring it from rasterized lines.
    """
    points = np.asarray(pts_xy, dtype=float)
    neighbors: Dict[int, set[int]] = {}
    quad_vertices: List[set[int]] = []
    edge_counts = {}
    point_tree = cKDTree(points)
    for q in quads:
        ids = [int(value) for value in q.get("indices", [])]
        if len(ids) != 4:
            continue
        quad_vertices.append(set(ids))
        for first, second in zip(ids, ids[1:] + ids[:1]):
            neighbors.setdefault(first, set()).add(second)
            neighbors.setdefault(second, set()).add(first)
            edge = tuple(sorted((first, second)))
            edge_counts[edge] = edge_counts.get(edge, 0) + 1
    # Retained layer segments exist even when neither adjacent cell is filled.
    # Omitting these edges misclassifies a closed triangular hole as open space.
    for first, second in layer_edges or []:
        first, second = int(first), int(second)
        neighbors.setdefault(first, set()).add(second)
        neighbors.setdefault(second, set()).add(first)
        edge_counts.setdefault(tuple(sorted((first, second))), 0)
    max_edge = float(TRIANGULAR_GAP_MAX_EDGE_RATIO) * max(float(atom_spacing), EPS)
    gaps: List[dict] = []
    for first in sorted(neighbors):
        for second in sorted((value for value in neighbors[first] if value > first)):
            for third in sorted(neighbors[first].intersection(neighbors[second])):
                if third <= second:
                    continue
                vertex_set = {int(first), int(second), int(third)}
                if any((vertex_set.issubset(face) for face in quad_vertices)):
                    continue
                ids = [int(first), int(second), int(third)]
                tri = points[np.asarray(ids, dtype=int)]
                if any(edge_counts[tuple(sorted((ids[k], ids[(k + 1) % 3])))] > 1 for k in range(3)):
                    continue
                center = tri.mean(axis=0)
                nearby = point_tree.query_ball_point(center, np.linalg.norm(tri - center, axis=1).max())
                other = [k for k in nearby if k not in vertex_set]
                if other:
                    offsets = points[other, None, :] - tri[None, :, :]
                    edges = np.roll(tri, -1, axis=0) - tri
                    sides = edges[None, :, 0] * offsets[:, :, 1] - edges[None, :, 1] * offsets[:, :, 0]
                    tol = 1e-10 * max(np.max(np.sum(edges ** 2, axis=1)), EPS)
                    if np.any(np.all(sides >= -tol, axis=1) | np.all(sides <= tol, axis=1)):
                        continue
                lengths = [
                    float(np.linalg.norm(tri[(index + 1) % 3] - tri[index]))
                    for index in range(3)
                ]
                if max(lengths) > max_edge + EPS:
                    continue
                area = 0.5 * abs(cross2d(tri[1] - tri[0], tri[2] - tri[0]))
                if area <= EPS:
                    continue
                gaps.append(
                    {
                        "vertex_ids": ids,
                        "centroid": np.mean(tri, axis=0),
                        "area": float(area),
                        "max_edge_length": float(max(lengths)),
                    }
                )
    return gaps


def consecutive_tilt_runs(quads: Sequence[Mapping[str, object]]) -> List[dict]:
    """Split every layer pair into consecutive, same-tilt quadrilateral runs."""
    grouped: Dict[Tuple[int, int], List[int]] = {}
    for position, q in enumerate(quads):
        grouped.setdefault(_quad_pair(q), []).append(int(position))
    runs: List[dict] = []
    for pair, positions in sorted(grouped.items()):
        by_position = {
            (int(quads[position]["i"]), int(quads[position]["j"])): int(position)
            for position in positions
        }
        visited: set[int] = set()
        for start in sorted(positions):
            if start in visited:
                continue
            sign = int(quads[start].get("geometric_tilt_sign", 0))
            pending = [int(start)]
            visited.add(int(start))
            members: List[int] = []
            while pending:
                position = pending.pop()
                members.append(int(position))
                q = quads[position]
                for neighbor_coordinate in (
                    (int(q["i"]) - 1, int(q["j"]) - 1),
                    (int(q["i"]) + 1, int(q["j"]) + 1),
                ):
                    neighbor = by_position.get(neighbor_coordinate)
                    if neighbor is None or neighbor in visited:
                        continue
                    if int(quads[neighbor].get("geometric_tilt_sign", 0)) != sign:
                        continue
                    visited.add(int(neighbor))
                    pending.append(int(neighbor))
            centers = np.asarray(
                [np.mean(np.asarray(quads[position]["pts"], dtype=float), axis=0) for position in members],
                dtype=float,
            )
            direction_classes = {
                int(quads[position]["direction_class"])
                for position in members
                if quads[position].get("direction_class", None) is not None
                and np.isfinite(float(quads[position].get("direction_class", np.nan)))
            }
            runs.append(
                {
                    "pair": pair,
                    "sign": int(sign),
                    "positions": sorted(members),
                    "keys": [_quad_key(quads[position]) for position in sorted(members)],
                    "centers": centers,
                    "center": np.mean(centers, axis=0),
                    "direction_class": next(iter(direction_classes))
                    if len(direction_classes) == 1
                    else None,
                }
            )
    return runs


def _direction_classes_compatible(first: Optional[int], second: Optional[int]) -> bool:
    return first is None or second is None or int(first) == int(second)


def _shared_complete_edge_count(
    candidates: Sequence[Mapping[str, object]], reference: Sequence[Mapping[str, object]]
) -> int:
    reference_edges = {
        tuple(sorted((ids[index], ids[(index + 1) % 4])))
        for q in reference
        for ids in [[int(value) for value in q.get("indices", [])]]
        if len(ids) == 4
        for index in range(4)
    }
    return int(
        sum(
            tuple(sorted((ids[index], ids[(index + 1) % 4]))) in reference_edges
            for q in candidates
            for ids in [[int(value) for value in q.get("indices", [])]]
            if len(ids) == 4
            for index in range(4)
        )
    )


def triangular_gaps_at_both_run_ends(block, gaps):
    """Require two distinct empty triangles incident to opposite strip ends."""
    if not block:
        return False
    ordered = sorted(block, key=lambda q: (int(q['i']), int(q['j'])))
    first, last = ordered[0]['indices'], ordered[-1]['indices']
    ends = [set((int(first[0]), int(first[3]))), set((int(last[1]), int(last[2])))]
    matches = [[k for k, gap in enumerate(gaps) if edge.issubset(set(gap['vertex_ids']))]
               for edge in ends]
    return any(a != b for a in matches[0] for b in matches[1])


def candidate_layer_edges(candidates):
    return sorted({tuple(sorted((int(q['indices'][a]), int(q['indices'][b]))))
                   for q in candidates for a, b in [(0, 1), (2, 3)]})


def island_gap_eligibility(block, gaps, layer_edges, domains=None):
    if triangular_gaps_at_both_run_ends(block, gaps):
        return 'two_terminal_triangles'
    # At a genuine layer termination, one flank of the island is outside the
    # layer domain. Repair its remaining triangular hole without extrapolation.
    ordered = sorted(block, key=lambda q: (int(q['i']), int(q['j'])))
    first, last = ordered[0]['indices'], ordered[-1]['indices']
    ends = [set((int(first[0]), int(first[3]))), set((int(last[1]), int(last[2])))]
    degree = {}
    for a, b in layer_edges:
        degree[a] = degree.get(a, 0) + 1
        degree[b] = degree.get(b, 0) + 1
    incident = [any(edge.issubset(set(gap['vertex_ids'])) for gap in gaps) for edge in ends]
    terminal = [any(degree.get(v, 0) == 1 for v in edge) for edge in ends]
    if (incident[0] and terminal[1]) or (incident[1] and terminal[0]):
        return 'triangle_at_real_layer_termination'
    # The admissible strip can end before the physical layer does, because a
    # third layer intervenes. Use the actual candidate domain, not a distance
    # threshold or an assumption that global layer IDs are consecutive.
    domain = (domains or {}).get(_quad_pair(ordered[0]))
    if domain is not None:
        min_i, max_i, min_j, max_j = domain
        left_boundary = ordered[0]['i'] == min_i or ordered[0]['j'] == min_j
        right_boundary = ordered[-1]['i'] == max_i or ordered[-1]['j'] == max_j
        if (incident[0] and right_boundary) or (incident[1] and left_boundary):
            return 'triangle_at_admissible_strip_boundary'
    return None



def reorient_and_refill_until_stable(points, selected, candidates, layer_edges=None):
    """Re-detect islands after each pass and fill newly available legal cells."""
    spacing = max(float(estimate_nn_spacing(points)), EPS)
    layer_edges = candidate_layer_edges(candidates) if layer_edges is None else layer_edges
    initial_gaps = len(triangular_mesh_gaps(selected, points, spacing, layer_edges))
    working = list(selected)
    records, rounds = [], []
    total_detected = 0
    total_added = 0
    tree = cKDTree(points)
    # Each accepted flip lowers the triangle count. Refill is allowed only if
    # it does not introduce new triangles, so the loop has a finite potential.
    for iteration in range(initial_gaps + 1):
        before = len(working)
        working, meta = reorient_isolated_tilt_blocks(points, working, candidates, layer_edges=layer_edges)
        records.extend(meta['isolated_tilt_reorientation_blocks'])
        total_detected += meta['num_isolated_tilt_blocks_detected']
        flips = meta['num_isolated_tilt_blocks_reoriented']
        if not flips:
            break
        occupied = {slot for q in working for slot in interval_quad_slots(q)}
        keys = {_quad_key(q) for q in working}
        spatial = _QuadSpatialIndex(2.5 * spacing)
        for q in working:
            spatial.add(q)
        gap_count = len(triangular_mesh_gaps(working, points, spacing, layer_edges))
        filled = 0
        for raw in sorted(candidates, key=interval_candidate_priority):
            if _quad_key(raw) in keys or occupied.intersection(interval_quad_slots(raw)):
                continue
            if nonvertex_points_inside_quad(raw, points, tree):
                continue
            if any(quad_overlap_area(raw, other) > 0 for other in spatial.neighbors(raw)):
                continue
            new_gap_count = len(triangular_mesh_gaps(working + [raw], points, spacing, layer_edges))
            if new_gap_count > gap_count:
                continue
            q = dict(raw, post_formation_fill=True,
                     selection_stage='after_island_flip_distance_fill')
            working.append(q)
            spatial.add(q)
            occupied.update(interval_quad_slots(q))
            keys.add(_quad_key(q))
            gap_count = new_gap_count
            filled += 1
        total_added += len(working) - before
        rounds.append(dict(iteration=iteration + 1, flips=flips,
                           quads_before=before, quads_after=len(working), refill_quads=filled))
    _sort_and_number_quads(working)
    return working, dict(
        isolated_tilt_reorientation_enabled=True,
        isolated_tilt_block_definition='one_or_two_cells_with_two_triangles_or_one_triangle_opposite_a_proven_strip_boundary',
        isolated_tilt_target_rule='opposite_of_source_block_sign',
        num_triangular_gaps_before_reorientation=initial_gaps,
        num_triangular_gaps_after_reorientation=len(triangular_mesh_gaps(working, points, spacing, layer_edges)),
        num_isolated_tilt_blocks_detected=total_detected,
        num_isolated_tilt_blocks_reoriented=sum(r['status'] == 'reoriented' for r in records),
        num_quads_added_by_reorientation=total_added,
        isolated_tilt_reorientation_blocks=records,
        isolated_tilt_reorientation_rounds=rounds,
        postselection_fill_enabled=True)


def reorient_isolated_tilt_blocks(
    pts_xy: np.ndarray,
    selected: Sequence[dict],
    candidates: Sequence[dict],
    layer_edges=None,
) -> Tuple[List[dict], dict]:
    """Flip short runs bounded by two holes, or a hole and a strip boundary.

    Replacements have opposite tilt, preserve or increase coverage and strictly
    reduce triangular holes, while retaining the admissible candidate pool.
    This is a local topology exception to the initial distance-first ranking.
    """
    points = np.asarray(pts_xy, dtype=float)
    atom_spacing = max(float(estimate_nn_spacing(points)), EPS)
    working = [dict(q) for q in selected]
    unique_candidates = deduplicate_interval_candidates(candidates)
    layer_edges = candidate_layer_edges(candidates) if layer_edges is None else layer_edges
    initial_gaps = triangular_mesh_gaps(working, points, atom_spacing, layer_edges)
    candidate_domains = {}
    for pair, group in _group_quads_by_pair(unique_candidates).items():
        candidate_domains[pair] = (min(q['i'] for q in group), max(q['i'] for q in group),
                                   min(q['j'] for q in group), max(q['j'] for q in group))
    initial_runs = consecutive_tilt_runs(working)
    block_records: List[dict] = []
    candidate_blocks = []
    for run in initial_runs:
        if not (1 <= len(run['positions']) <= ISOLATED_TILT_BLOCK_MAX_QUADS) or not run['sign']:
            continue
        block = [working[position] for position in run['positions']]
        if not island_gap_eligibility(block, initial_gaps, layer_edges, candidate_domains):
            continue
        # The user's criterion is local: flip the island itself. An unrelated
        # distant large patch must not decide eligibility or the target sign.
        target = dict(sign=-int(run['sign']), positions=[], pair=run['pair'])
        candidate_blocks.append((run, target, 0.0))

    candidate_blocks.sort(
        key=lambda item: (
            float(item[0]["center"][1]),
            float(item[0]["center"][0]),
            int(item[0]["pair"][0]),
            int(item[0]["pair"][1]),
        )
    )
    point_tree = cKDTree(points)
    detected_count = int(len(candidate_blocks))

    for run, target, target_distance in candidate_blocks:
        current_by_key = {_quad_key(q): position for position, q in enumerate(working)}
        if any((key not in current_by_key for key in run["keys"])):
            block_records.append(
                {
                    "status": "skipped_after_neighboring_reorientation",
                    "layer_pair": list(run["pair"]),
                    "old_tilt_sign": int(run["sign"]),
                    "target_tilt_sign": int(target["sign"]),
                    "num_old_quads": int(len(run["keys"])),
                }
            )
            continue
        source_block_positions = sorted((int(current_by_key[key]) for key in run["keys"]))
        source_block = [working[position] for position in source_block_positions]
        source_centers = np.asarray(
            [np.mean(np.asarray(q["pts"], dtype=float), axis=0) for q in source_block],
            dtype=float,
        )
        current_gaps = triangular_mesh_gaps(working, points, atom_spacing, layer_edges)
        if not island_gap_eligibility(source_block, current_gaps, layer_edges, candidate_domains):
            block_records.append(
                {
                    "status": "triangle_resolved_by_neighboring_reorientation",
                    "layer_pair": list(run["pair"]),
                    "old_tilt_sign": int(run["sign"]),
                    "target_tilt_sign": int(target["sign"]),
                    "num_old_quads": int(len(source_block)),
                }
            )
            continue
        source_vertex_ids = {
            int(value) for q in source_block for value in q.get("indices", [])
        }
        source_slots = {slot for q in source_block for slot in interval_quad_slots(q)}
        occupied_by_slot: Dict[Tuple[int, int, str], List[int]] = {}
        for position, q in enumerate(working):
            for slot in interval_quad_slots(q):
                occupied_by_slot.setdefault(slot, []).append(int(position))

        # A tilt flip can require re-tiling one already-correct boundary cell of
        # the neighboring large patch. Admit at most two such support cells, and
        # only when they already have the target sign. They are not counted as
        # part of the isolated block itself.
        broad_options = []
        for raw_candidate in unique_candidates:
            if int(raw_candidate.get("geometric_tilt_sign", 0)) != int(target["sign"]):
                continue
            candidate_class = raw_candidate.get("direction_class", None)
            candidate_class = (
                int(candidate_class)
                if candidate_class is not None and np.isfinite(float(candidate_class))
                else None
            )
            if not _direction_classes_compatible(run["direction_class"], candidate_class):
                continue
            candidate_center = np.mean(np.asarray(raw_candidate["pts"], dtype=float), axis=0)
            locality = float(np.min(np.linalg.norm(source_centers - candidate_center, axis=1)))
            if locality > float(ISOLATED_TILT_REORIENTATION_RADIUS_RATIO) * atom_spacing + EPS:
                continue
            candidate_slots = set(interval_quad_slots(raw_candidate))
            shared_vertices = len(
                source_vertex_ids.intersection(
                    (int(value) for value in raw_candidate.get("indices", []))
                )
            )
            if not candidate_slots.intersection(source_slots) and shared_vertices < 2:
                continue
            conflicts = sorted(
                {
                    position
                    for slot in candidate_slots
                    for position in occupied_by_slot.get(slot, [])
                    if position not in source_block_positions
                }
            )
            broad_options.append(
                (
                    locality,
                    -shared_vertices,
                    float(raw_candidate.get("cross_layer_edge_length_sum", np.inf)),
                    conflicts,
                    raw_candidate,
                )
            )
        broad_options.sort(
            key=lambda item: (item[0], item[1], item[2], _quad_key(item[4]))
        )
        support_positions: List[int] = []
        if broad_options and not any((not item[3] for item in broad_options)):
            for _locality, _shared, _distance, conflicts, _candidate in broad_options:
                if not conflicts or len(conflicts) > 2:
                    continue
                if all(
                    int(working[position].get("geometric_tilt_sign", 0)) == int(target["sign"])
                    for position in conflicts
                ):
                    support_positions = [int(position) for position in conflicts]
                    break

        block_positions = sorted(set(source_block_positions + support_positions))
        block = [working[position] for position in block_positions]
        fixed = [q for position, q in enumerate(working) if position not in set(block_positions)]
        fixed_keys = {_quad_key(q) for q in fixed}
        fixed_slots = {slot for q in fixed for slot in interval_quad_slots(q)}
        fixed_spatial = _QuadSpatialIndex(max(2.5 * atom_spacing, EPS))
        for q in fixed:
            fixed_spatial.add(q)
        block_centers = np.asarray(
            [np.mean(np.asarray(q["pts"], dtype=float), axis=0) for q in block], dtype=float
        )
        block_vertex_ids = {
            int(value) for q in block for value in q.get("indices", [])
        }
        block_slots = {slot for q in block for slot in interval_quad_slots(q)}
        local_pool = []
        for raw_candidate in unique_candidates:
            if int(raw_candidate.get("geometric_tilt_sign", 0)) != int(target["sign"]):
                continue
            if _quad_key(raw_candidate) in fixed_keys:
                continue
            candidate_class = raw_candidate.get("direction_class", None)
            candidate_class = (
                int(candidate_class)
                if candidate_class is not None and np.isfinite(float(candidate_class))
                else None
            )
            if not _direction_classes_compatible(run["direction_class"], candidate_class):
                continue
            candidate_center = np.mean(np.asarray(raw_candidate["pts"], dtype=float), axis=0)
            locality = float(np.min(np.linalg.norm(block_centers - candidate_center, axis=1)))
            if locality > float(ISOLATED_TILT_REORIENTATION_RADIUS_RATIO) * atom_spacing + EPS:
                continue
            candidate_slots = set(interval_quad_slots(raw_candidate))
            shared_vertices = len(
                block_vertex_ids.intersection((int(value) for value in raw_candidate.get("indices", [])))
            )
            if not candidate_slots.intersection(block_slots) and shared_vertices < 2:
                continue
            if candidate_slots.intersection(fixed_slots):
                continue
            if nonvertex_points_inside_quad(raw_candidate, points, point_tree):
                continue
            if any(
                quad_overlap_area(raw_candidate, other) > 0.0
                for other in fixed_spatial.neighbors(raw_candidate)
            ):
                continue
            local_pool.append(
                (
                    locality,
                    -shared_vertices,
                    float(raw_candidate.get("cross_layer_edge_length_sum", np.inf)),
                    raw_candidate,
                )
            )
        local_pool.sort(
            key=lambda item: (
                item[0], item[1], item[2], _quad_key(item[3])
            )
        )
        local_candidates = [
            item[3] for item in local_pool[: int(ISOLATED_TILT_MAX_LOCAL_CANDIDATES)]
        ]
        local_radius = 4.0 * atom_spacing
        block_center = np.mean(block_centers, axis=0)
        local_fixed = [
            q
            for q in fixed
            if float(
                np.linalg.norm(
                    np.mean(np.asarray(q["pts"], dtype=float), axis=0) - block_center
                )
            )
            <= local_radius
        ]
        local_before = local_fixed + block
        local_gaps_before = triangular_mesh_gaps(local_before, points, atom_spacing, layer_edges)
        best = None
        for combination in itertools.chain.from_iterable(
            itertools.combinations(local_candidates, size)
            for size in (len(block), len(block) + 1)
        ):
            combination_slots: set[Tuple[int, int, str]] = set()
            valid = True
            for index, candidate in enumerate(combination):
                slots = set(interval_quad_slots(candidate))
                if combination_slots.intersection(slots):
                    valid = False
                    break
                combination_slots.update(slots)
                if any(
                    quad_overlap_area(candidate, previous) > 0.0
                    for previous in combination[:index]
                ):
                    valid = False
                    break
            if not valid:
                continue
            local_after = local_fixed + list(combination)
            local_gaps_after = triangular_mesh_gaps(local_after, points, atom_spacing, layer_edges)
            if len(local_gaps_after) >= len(local_gaps_before):
                continue
            # Every committed flip strictly lowers the global triangle count.
            # This guarantees termination of repeated detection and refill.
            if len(triangular_mesh_gaps(fixed + list(combination), points, atom_spacing, layer_edges)) >= len(current_gaps):
                continue
            support = _shared_complete_edge_count(combination, fixed)
            total_distance = float(
                sum(
                    float(q.get("cross_layer_edge_length_sum", np.inf))
                    for q in combination
                )
            )
            displacement = float(
                sum(
                    np.min(
                        np.linalg.norm(
                            block_centers
                            - np.mean(np.asarray(q["pts"], dtype=float), axis=0),
                            axis=1,
                        )
                    )
                    for q in combination
                )
            )
            priority = (
                -len(combination),
                int(len(local_gaps_after)),
                total_distance,
                -int(support),
                displacement,
                tuple(sorted((_quad_key(q) for q in combination))),
            )
            if best is None or priority < best[0]:
                best = (priority, combination, local_gaps_before, local_gaps_after)
        if best is None:
            block_records.append(
                {
                    "status": "no_admissible_triangle_reducing_replacement",
                    "layer_pair": list(run["pair"]),
                    "old_tilt_sign": int(run["sign"]),
                    "target_tilt_sign": int(target["sign"]),
                    "num_old_quads": int(len(source_block)),
                    "num_support_quads": int(len(support_positions)),
                    "num_local_candidates": int(len(local_candidates)),
                }
            )
            continue
        _priority, combination, local_gaps_before, local_gaps_after = best
        replacements = []
        for candidate in combination:
            replacement = dict(candidate)
            replacement["isolated_tilt_reorientation_applied"] = True
            replacement["isolated_tilt_original_sign"] = int(run["sign"])
            replacement["isolated_tilt_target_sign"] = int(target["sign"])
            replacement["isolated_tilt_source_block_size"] = int(len(source_block))
            replacement["isolated_tilt_support_block_size"] = int(len(support_positions))
            replacement["selection_stage"] = "isolated_tilt_block_reorientation"
            replacements.append(replacement)
        working = fixed + replacements
        block_records.append(
            {
                "status": "reoriented",
                "trigger": island_gap_eligibility(source_block, current_gaps, layer_edges, candidate_domains),
                "layer_pair": list(run["pair"]),
                "old_tilt_sign": int(run["sign"]),
                "target_tilt_sign": int(target["sign"]),
                "num_old_quads": int(len(source_block)),
                "num_support_quads": int(len(support_positions)),
                "num_new_quads": int(len(replacements)),
                "local_triangular_gaps_before": int(len(local_gaps_before)),
                "local_triangular_gaps_after": int(len(local_gaps_after)),
                "old_point_ids": [
                    [int(value) for value in q.get("indices", [])] for q in block
                ],
                "new_point_ids": [
                    [int(value) for value in q.get("indices", [])] for q in replacements
                ],
            }
        )
    for q in working:
        q.setdefault("isolated_tilt_reorientation_applied", False)
    _sort_and_number_quads(working)
    final_gaps = triangular_mesh_gaps(working, points, atom_spacing, layer_edges)
    return working, {
        "isolated_tilt_reorientation_enabled": True,
        "isolated_tilt_block_definition": "two_triangles_or_triangle_opposite_strip_boundary_and_consecutive_quads_less_than_3",
        "isolated_tilt_block_max_quads": int(ISOLATED_TILT_BLOCK_MAX_QUADS),
        "triangular_gap_nearby_ratio": float(TRIANGULAR_GAP_NEARBY_RATIO),
        "num_triangular_gaps_before_reorientation": int(len(initial_gaps)),
        "num_triangular_gaps_after_reorientation": int(len(final_gaps)),
        "num_isolated_tilt_blocks_detected": detected_count,
        "num_isolated_tilt_blocks_reoriented": int(
            sum(record.get("status") == "reoriented" for record in block_records)
        ),
        "isolated_tilt_reorientation_blocks": block_records,
    }


def point_strictly_inside_convex_polygon(point: np.ndarray, polygon: np.ndarray, tol: float = 1e-07) -> bool:
    poly = np.asarray(polygon, dtype=float)
    p = np.asarray(point, dtype=float)
    if poly.ndim != 2 or poly.shape[0] < 3:
        return False
    orient = 1.0 if polygon_area_signed(poly) >= 0 else -1.0
    for i in range(len(poly)):
        edge_a = poly[i]
        edge_b = poly[(i + 1) % len(poly)]
        if orient * cross2d(edge_b - edge_a, p - edge_a) <= tol:
            return False
    return True


def nonvertex_points_inside_quad(
    q: Mapping[str, object], pts_xy: np.ndarray, point_tree: Optional[cKDTree] = None
) -> List[int]:
    pts = np.asarray(pts_xy, dtype=float)
    if len(pts) == 0:
        return []
    tree = cKDTree(pts) if point_tree is None else point_tree
    qpts = np.asarray(q["pts"], dtype=float)
    min_xy = np.min(qpts, axis=0)
    max_xy = np.max(qpts, axis=0)
    center_xy = 0.5 * (min_xy + max_xy)
    search_radius = 0.5 * float(np.linalg.norm(max_xy - min_xy)) + 1e-07
    vertex_ids = {int(idx) for idx in q.get("indices", [])}
    contained: List[int] = []
    nearby_point_ids = sorted((int(pid) for pid in tree.query_ball_point(center_xy, search_radius)))
    for pid in nearby_point_ids:
        point = pts[int(pid)]
        if int(pid) in vertex_ids:
            continue
        if np.any(point <= min_xy + 1e-07) or np.any(point >= max_xy - 1e-07):
            continue
        if point_strictly_inside_convex_polygon(point, qpts):
            contained.append(int(pid))
    return contained


def remove_quads_containing_nonvertex_points(
    quads: List[dict], pts_xy: np.ndarray
) -> Tuple[List[dict], List[dict]]:
    if not quads:
        return (quads, [])
    pts = np.asarray(pts_xy, dtype=float)
    point_tree = cKDTree(pts)
    kept: List[dict] = []
    removed: List[dict] = []
    for q in quads:
        contained_point_ids = nonvertex_points_inside_quad(q, pts, point_tree)
        if not contained_point_ids:
            kept.append(q)
            continue
        contained_point_id = int(contained_point_ids[0])
        q_removed = dict(q)
        q_removed["removed_reason"] = "contains_nonvertex_atom_point"
        q_removed["contained_point_id"] = contained_point_id
        q_removed["contained_point_ids"] = ";".join((str(value) for value in contained_point_ids))
        q_removed["contained_point_x"] = float(pts[contained_point_id, 0])
        q_removed["contained_point_y"] = float(pts[contained_point_id, 1])
        removed.append(q_removed)
    _sort_and_number_quads(kept)
    return (kept, removed)


def layer_interval_t_diffs(layer: dict) -> np.ndarray:
    t = np.asarray(layer.get("t", []), dtype=float)
    if len(t) < 2:
        return np.asarray([], dtype=float)
    diffs = np.diff(t)
    return diffs[np.isfinite(diffs) & (diffs > EPS)]


def median_positive_or(values: np.ndarray, fallback: float) -> float:
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals) & (vals > EPS)]
    if len(vals) == 0:
        return float(max(fallback, EPS))
    return float(np.median(vals))


def pair_typical_t_step(layer_a: dict, layer_b: dict, atom_spacing: float) -> float:
    vals = [
        median_positive_or(layer_interval_t_diffs(layer_a), atom_spacing),
        median_positive_or(layer_interval_t_diffs(layer_b), atom_spacing),
        float(atom_spacing),
    ]
    vals = [v for v in vals if np.isfinite(v) and v > EPS]
    return float(np.median(vals)) if vals else 1.0


def layer_endpoint_merge_options(
    pts_xy: np.ndarray,
    layer_a: dict,
    layer_b: dict,
    tangent: np.ndarray,
    atom_spacing: float,
) -> List[dict]:
    spacing = max(float(atom_spacing), EPS)
    options = []

    def layer_direction_sign(layer: dict) -> int:
        indices = np.asarray(layer.get("indices", []), dtype=int)
        signs = []
        for a_idx, b_idx in zip(indices[:-1], indices[1:]):
            signed_angle = directed_angle_to_tangent_deg(pts_xy[int(b_idx)] - pts_xy[int(a_idx)], tangent)
            sign = directed_angle_sign(signed_angle)
            if sign != 0:
                signs.append(sign)
        if not signs:
            return 0
        signed_sum = int(np.sum(signs))
        if signed_sum == 0:
            return 0
        return 1 if signed_sum > 0 else -1

    endpoint_specs = (("a_tail_to_b_head", layer_a, layer_b), ("b_tail_to_a_head", layer_b, layer_a))
    for order_hint, tail_layer, head_layer in endpoint_specs:
        tail_idx = int(tail_layer["indices"][-1])
        head_idx = int(head_layer["indices"][0])
        tail_point = np.asarray(pts_xy[tail_idx], dtype=float)
        head_point = np.asarray(pts_xy[head_idx], dtype=float)
        delta = head_point - tail_point
        endpoint_distance = float(np.linalg.norm(delta))
        t_delta = float(head_layer["t"][0] - tail_layer["t"][-1])
        signed_direction_angle = directed_angle_to_tangent_deg(delta, tangent)
        direction_angle = (
            abs(float(signed_direction_angle)) if np.isfinite(signed_direction_angle) else np.inf
        )
        if t_delta < -0.1 * spacing:
            continue
        connection_sign = directed_angle_sign(signed_direction_angle)
        tail_sign = layer_direction_sign(tail_layer)
        head_sign = layer_direction_sign(head_layer)
        features = neighbor_edge_features(tail_point, head_point, tangent, spacing)
        accepted, acceptance_reason = same_layer_edge_decision(features)
        options.append(
            {
                "order_hint": order_hint,
                "tail_point_id": tail_idx,
                "head_point_id": head_idx,
                "endpoint_distance": endpoint_distance,
                "t_delta": t_delta,
                "direction_angle_deg": float(direction_angle),
                "signed_direction_angle_deg": float(signed_direction_angle),
                "tail_direction_sign": int(tail_sign),
                "head_direction_sign": int(head_sign),
                "connection_direction_sign": int(connection_sign),
                "layer_continuity_accepted": bool(accepted),
                "layer_continuity_acceptance_reason": str(acceptance_reason),
                **features,
            }
        )
    return options


def layer_segments_should_merge(
    pts_xy: np.ndarray,
    layer_a: dict,
    layer_b: dict,
    atom_spacing: float,
    tangent: np.ndarray,
) -> Tuple[bool, dict]:
    spacing = max(float(atom_spacing), EPS)
    options = layer_endpoint_merge_options(pts_xy, layer_a, layer_b, tangent, spacing)
    if not options:
        return (
            False,
            {"endpoint_distance": np.inf, "direction_angle_deg": np.inf, "order_hint": "no_tail_head_order"},
        )
    accepted_options = [option for option in options if bool(option["layer_continuity_accepted"])]
    best = max(
        accepted_options or options,
        key=lambda item: (-float(item["endpoint_distance"]), -float(item["direction_angle_deg"])),
    )
    allowed = bool(best["layer_continuity_accepted"])
    metrics = {
        key: best[key]
        for key in (
            "endpoint_distance",
            "t_delta",
            "direction_angle_deg",
            "neighbor_distance_ratio",
            "neighbor_angle_deviation_deg",
            "layer_continuity_acceptance_reason",
            "order_hint",
            "tail_point_id",
            "head_point_id",
        )
    }
    metrics["signed_direction_angle_deg"] = float(best.get("signed_direction_angle_deg", np.nan))
    metrics.update(
        {
            key: int(best.get(key, 0))
            for key in ("tail_direction_sign", "head_direction_sign", "connection_direction_sign")
        }
    )
    return (bool(allowed), metrics)


def merge_contiguous_layer_segments(
    pts_xy: np.ndarray,
    layers: List[dict],
    tangent: np.ndarray,
    normal: np.ndarray,
    atom_spacing: float,
) -> Tuple[List[dict], List[dict]]:
    if len(layers) < 2:
        return (layers, [])
    class_ids = sorted(
        {layer_direction_class(layer) for layer in layers if layer_direction_class(layer) is not None}
    )
    if len(class_ids) > 1:
        merged_layers: List[dict] = []
        merged_rows: List[dict] = []
        for class_id in class_ids:
            group = [layer for layer in layers if layer_direction_class(layer) == class_id]
            if not group:
                continue
            first = group[0]
            class_tangent = _layer_vector(first, (tangent[0], tangent[1]))
            class_tangent = canonical_axis(class_tangent)
            class_normal = _upward_normal(class_tangent)
            group_merged, group_rows = merge_contiguous_layer_segments(
                pts_xy, group, class_tangent, class_normal, atom_spacing
            )
            for row in group_rows:
                row["direction_class"] = int(class_id)
            merged_layers.extend(group_merged)
            merged_rows.extend(group_rows)
        merged_layers.sort(key=lambda item: (int(item.get("direction_class", 0)), float(item["mean_n"])))
        for layer_id, layer in enumerate(merged_layers):
            layer["layer_id"] = int(layer_id)
        return (merged_layers, merged_rows)
    working = relabel_layers_by_normal(list(layers), tangent)
    merge_rows: List[dict] = []
    pass_id = 0
    while True:
        best_key: Optional[Tuple[float, float, int, int]] = None
        best_payload: Optional[Tuple[int, int, dict]] = None
        for i in range(len(working)):
            for j in range(i + 1, len(working)):
                should_merge, metrics = layer_segments_should_merge(
                    pts_xy, working[i], working[j], atom_spacing, tangent
                )
                if not should_merge:
                    continue
                key = (
                    float(metrics["endpoint_distance"]),
                    float(metrics["direction_angle_deg"]),
                    int(working[i]["layer_id"]),
                    int(working[j]["layer_id"]),
                )
                if best_key is None or key < best_key:
                    best_key = key
                    best_payload = (i, j, metrics)
        if best_payload is None:
            break
        i, j, metrics = best_payload
        layer_a = working[i]
        layer_b = working[j]
        old_ids = [int(layer_a["layer_id"]), int(layer_b["layer_id"])]
        merged_indices = np.concatenate(
            [np.asarray(layer_a["indices"], dtype=int), np.asarray(layer_b["indices"], dtype=int)]
        )
        merged = make_single_layer_with_tangent(
            pts_xy, merged_indices, tangent, normal, source="post_merge_tail_head_distance"
        )
        direction_keys = (
            *_DIRECTION_CLASS_FIELDS,
            *_ORIENTATION_DEFAULTS,
            "direction_class",
            "direction_class_angle_deg",
            "direction_class_num_points",
            "direction_class_fraction",
            "direction_class_raw_fraction",
            "direction_class_layered_num_points",
            "direction_class_layered_fraction",
            "direction_class_filter_min_fraction",
            "direction_class_filter_status",
        )
        merged.update({key: layer_a[key] for key in direction_keys if key in layer_a})
        merge_rows.append(
            {
                "merge_pass": int(pass_id),
                "old_layer_a": old_ids[0],
                "old_layer_b": old_ids[1],
                "old_count_a": int(len(layer_a["indices"])),
                "old_count_b": int(len(layer_b["indices"])),
                "new_count": int(len(merged["indices"])),
                "new_mean_n": float(merged["mean_n"]),
                "new_t_min": float(merged["t_min"]),
                "new_t_max": float(merged["t_max"]),
                "direction_class": layer_direction_class(merged),
                **metrics,
            }
        )
        working = [layer for pos, layer in enumerate(working) if pos not in (i, j)]
        working.append(merged)
        working = relabel_layers_by_normal(working, tangent)
        pass_id += 1
    return (working, merge_rows)


def robust_log_location_scale(values: Sequence[float]) -> Tuple[float, float]:
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals) & (vals > EPS)]
    if len(vals) == 0:
        return (np.nan, np.nan)
    logged = np.log(vals)
    center = float(np.median(logged))
    mad_scale = 1.482602218505602 * float(np.median(np.abs(logged - center)))
    if len(logged) >= 4:
        q25, q75 = np.quantile(logged, [0.25, 0.75])
        iqr_scale = float((q75 - q25) / 1.3489795003921634)
    else:
        iqr_scale = 0.0
    return (center, float(max(mad_scale, iqr_scale, EPS)))


def annotate_layer_interval_length_quality(records: Sequence[dict]) -> None:
    by_class: Dict[Optional[int], List[dict]] = {}
    by_layer: Dict[Tuple[Optional[int], int], List[dict]] = {}
    for record in records:
        class_id = record.get("direction_class", None)
        layer_key = (class_id, int(record["layer_id"]))
        by_class.setdefault(class_id, []).append(record)
        by_layer.setdefault(layer_key, []).append(record)
    class_stats = {
        class_id: robust_log_location_scale([float(record["layer_interval_length"]) for record in group])
        for class_id, group in by_class.items()
    }
    for layer_key, group in by_layer.items():
        class_center, class_scale = class_stats[layer_key[0]]
        if len(group) >= ROBUST_LAYER_EDGE_MIN_LOCAL_INTERVALS:
            local_center, local_scale = robust_log_location_scale(
                [float(record["layer_interval_length"]) for record in group]
            )
            center = local_center
            scale = max(float(local_scale), float(class_scale))
            reference = "layer_median_with_orientation_scale"
        else:
            center = class_center
            scale = class_scale
            reference = "orientation_class_median"
        for record in group:
            length = float(record["layer_interval_length"])
            logged = float(np.log(max(length, EPS)))
            if not np.isfinite(center) or not np.isfinite(scale):
                robust_z = 0.0
            elif scale <= EPS:
                robust_z = 0.0 if abs(logged - center) <= EPS else float(np.copysign(np.inf, logged - center))
            else:
                robust_z = float((logged - center) / scale)
            record["layer_interval_reference_length"] = float(np.exp(center))
            record["layer_interval_robust_scale_log"] = float(scale)
            record["layer_interval_modified_z"] = robust_z
            record["layer_interval_length_ratio_to_reference"] = float(
                length / max(float(np.exp(center)), EPS)
            )
            length_ratio = float(record["layer_interval_length_ratio_to_reference"])
            record["layer_interval_length_outlier"] = bool(
                abs(robust_z) > ROBUST_LAYER_EDGE_MODIFIED_Z_LIMIT
                and (
                    length_ratio < ROBUST_LAYER_EDGE_MIN_LENGTH_RATIO
                    or length_ratio > ROBUST_LAYER_EDGE_MAX_LENGTH_RATIO
                )
            )
            record["layer_interval_length_outlier_direction"] = (
                "short"
                if record["layer_interval_length_outlier"] and robust_z < 0.0
                else "long"
                if record["layer_interval_length_outlier"] and robust_z > 0.0
                else ""
            )
            record["layer_interval_length_reference"] = reference


def layer_interval_records(pts_xy: np.ndarray, layers: Sequence[dict]) -> List[dict]:
    records: List[dict] = []
    for layer in layers:
        indices = np.asarray(layer.get("indices", []), dtype=int)
        t = np.asarray(layer.get("t", []), dtype=float)
        n = np.asarray(layer.get("n", []), dtype=float)
        if len(indices) < 2:
            continue
        for interval_i in range(len(indices) - 1):
            first = int(indices[interval_i])
            second = int(indices[interval_i + 1])
            rec = {
                "layer": layer,
                "layer_id": int(layer["layer_id"]),
                "i": int(interval_i),
                "indices": (first, second),
                "t_mid": float(0.5 * (t[interval_i] + t[interval_i + 1])),
                "n_mid": float(0.5 * (n[interval_i] + n[interval_i + 1])),
                "mean_n": float(layer.get("mean_n", np.nan)),
                "direction_class": layer_direction_class(layer),
                "layer_interval_length": float(np.linalg.norm(pts_xy[second] - pts_xy[first])),
            }
            rec["key"] = (int(rec["layer_id"]), int(rec["i"]))
            records.append(rec)
    annotate_layer_interval_length_quality(records)
    return records


def prune_redundant_points_between_short_layer_intervals(
    pts_xy: np.ndarray, layers: Sequence[dict], atom_spacing: float
) -> Tuple[List[dict], List[dict], List[int]]:
    working = list(layers)
    audit_rows: List[dict] = []
    skipped_point_ids: set[int] = set()
    max_passes = max(1, sum((len(layer.get("indices", [])) for layer in working)))
    for pass_id in range(max_passes):
        records = layer_interval_records(pts_xy, working)
        records_by_layer: Dict[int, List[dict]] = {}
        for record in records:
            records_by_layer.setdefault(int(record["layer_id"]), []).append(record)
        options = []
        for layer_position, layer in enumerate(working):
            layer_id = int(layer["layer_id"])
            layer_records = sorted(records_by_layer.get(layer_id, []), key=lambda record: int(record["i"]))
            tangent = _layer_tangent(layer)
            for left, right in zip(layer_records[:-1], layer_records[1:]):
                if int(right["i"]) != int(left["i"]) + 1:
                    continue
                if not (
                    float(left.get("layer_interval_length_ratio_to_reference", np.inf))
                    < ROBUST_LAYER_EDGE_MIN_LENGTH_RATIO
                    and float(right.get("layer_interval_length_ratio_to_reference", np.inf))
                    < ROBUST_LAYER_EDGE_MIN_LENGTH_RATIO
                ):
                    continue
                left_indices = tuple((int(value) for value in left["indices"]))
                right_indices = tuple((int(value) for value in right["indices"]))
                if left_indices[1] != right_indices[0]:
                    continue
                first_id = left_indices[0]
                skipped_id = left_indices[1]
                last_id = right_indices[1]
                bridge_length = float(np.linalg.norm(pts_xy[last_id] - pts_xy[first_id]))
                reference_length = float(
                    np.median(
                        [
                            float(left["layer_interval_reference_length"]),
                            float(right["layer_interval_reference_length"]),
                        ]
                    )
                )
                bridge_ratio = bridge_length / max(reference_length, EPS)
                bridge_features = neighbor_edge_features(
                    pts_xy[first_id], pts_xy[last_id], tangent, atom_spacing
                )
                bridge_continuous, _ = same_layer_edge_decision(bridge_features)
                if not (
                    bridge_continuous
                    and ROBUST_LAYER_EDGE_MIN_LENGTH_RATIO
                    <= bridge_ratio
                    <= ROBUST_LAYER_EDGE_MAX_LENGTH_RATIO
                ):
                    continue
                options.append(
                    (
                        abs(float(np.log(max(bridge_ratio, EPS)))),
                        int(layer_id),
                        int(left["i"]),
                        int(skipped_id),
                        int(layer_position),
                        {
                            "pruning_pass": int(pass_id + 1),
                            "layer_id": int(layer_id),
                            "skipped_point_id": int(skipped_id),
                            "first_point_id": int(first_id),
                            "last_point_id": int(last_id),
                            "left_interval_length": float(left["layer_interval_length"]),
                            "right_interval_length": float(right["layer_interval_length"]),
                            "bridge_length": bridge_length,
                            "reference_length": reference_length,
                            "bridge_length_ratio_to_reference": bridge_ratio,
                        },
                    )
                )
        if not options:
            break
        *_priority, layer_position, audit = min(options)
        layer = working[int(layer_position)]
        skipped_id = int(audit["skipped_point_id"])
        retained_indices = np.asarray(
            [int(value) for value in layer.get("indices", []) if int(value) != skipped_id], dtype=int
        )
        if len(retained_indices) < 2:
            break
        tangent = _layer_tangent(layer)
        normal = _upward_normal(tangent)
        rebuilt = _rebuild_layer(pts_xy, retained_indices, tangent, normal, layer, "redundant_point_pruned")
        rebuilt["layer_id"] = int(layer["layer_id"])
        working[int(layer_position)] = rebuilt
        skipped_point_ids.add(skipped_id)
        audit_rows.append(audit)
    return (working, audit_rows, sorted(skipped_point_ids))


def make_quad_record_from_interval_records(
    pts_xy: np.ndarray,
    rec_a: Mapping[str, object],
    rec_b: Mapping[str, object],
    atom_spacing: float,
    target_quad_angle_deg: float,
    distance_sum: float,
    *,
    candidate_rejection_counts: Optional[Dict[str, int]] = None,
) -> Optional[dict]:
    layer_a_raw = rec_a["layer"]
    layer_b_raw = rec_b["layer"]
    if float(layer_a_raw.get("mean_n", 0.0)) <= float(layer_b_raw.get("mean_n", 0.0)):
        top_rec = rec_a
        bottom_rec = rec_b
    else:
        top_rec = rec_b
        bottom_rec = rec_a
    top_layer = top_rec["layer"]
    bottom_layer = bottom_rec["layer"]
    top_i = int(top_rec["i"])
    bottom_i = int(bottom_rec["i"])
    top_indices = tuple((int(x) for x in top_rec["indices"]))
    bottom_indices = tuple((int(x) for x in bottom_rec["indices"]))
    idx = [top_indices[0], top_indices[1], bottom_indices[1], bottom_indices[0]]
    topology_t_center = float(0.5 * (float(top_rec["t_mid"]) + float(bottom_rec["t_mid"])))
    layer_tangent = _layer_vector(top_layer)
    q = make_quad_record_from_indices(
        pts_xy,
        idx,
        int(top_layer["layer_id"]),
        int(bottom_layer["layer_id"]),
        top_i,
        bottom_i,
        topology_t_center,
        layer_tangent,
        target_quad_angle_deg,
        candidate_rejection_counts,
    )
    if q is None:
        return None
    # Geometric ordering must preserve the two recovered straight-layer intervals.
    if (set(q["indices"][:2]) != set(top_indices)
            or set(q["indices"][2:]) != set(bottom_indices)):
        count_candidate_rejection(candidate_rejection_counts, "layer_vertex_correspondence")
        return None
    cross_layer_lengths = np.asarray([q["left_edge_length"], q["right_edge_length"]], dtype=float)
    cross_layer_ratio = float(np.max(cross_layer_lengths) / max(float(atom_spacing), EPS))
    if not np.isfinite(cross_layer_ratio) or cross_layer_ratio > QUAD_MAX_CROSS_LAYER_DISTANCE_RATIO:
        count_candidate_rejection(candidate_rejection_counts, "cross_layer_distance_limit")
        return None
    q["max_cross_layer_distance_ratio"] = cross_layer_ratio
    layer_tangent = canonical_axis(layer_tangent)
    layer_normal = np.asarray([-layer_tangent[1], layer_tangent[0]], dtype=float)
    left_cross_layer = np.asarray(q["pts"][3] - q["pts"][0], dtype=float)
    right_cross_layer = np.asarray(q["pts"][2] - q["pts"][1], dtype=float)
    cross_layer_normal_ratios = np.abs(
        np.asarray(
            [float(np.dot(left_cross_layer, layer_normal)), float(np.dot(right_cross_layer, layer_normal))],
            dtype=float,
        )
    ) / max(float(atom_spacing), EPS)
    min_cross_layer_normal_ratio = float(np.min(cross_layer_normal_ratios))
    if (
        not np.isfinite(min_cross_layer_normal_ratio)
        or min_cross_layer_normal_ratio < QUAD_MIN_CROSS_LAYER_NORMAL_RATIO
    ):
        count_candidate_rejection(candidate_rejection_counts, "cross_layer_normal_projection_limit")
        return None
    q["min_cross_layer_normal_projection_ratio"] = min_cross_layer_normal_ratio
    for prefix, interval_record in (("top", top_rec), ("bottom", bottom_rec)):
        q[f"{prefix}_layer_interval_modified_z"] = float(
            interval_record.get("layer_interval_modified_z", np.nan)
        )
        q[f"{prefix}_layer_interval_length_ratio_to_reference"] = float(
            interval_record.get("layer_interval_length_ratio_to_reference", np.nan)
        )
        q[f"{prefix}_layer_interval_length_outlier"] = bool(
            interval_record.get("layer_interval_length_outlier", False)
        )
    class_id = rec_a.get("direction_class", None)
    if class_id is not None and class_id == rec_b.get("direction_class", None):
        q["direction_class"] = int(class_id)
        q["direction_class_angle_deg"] = float(top_layer.get("direction_class_angle_deg", np.nan))
    typical_step = pair_typical_t_step(top_layer, bottom_layer, atom_spacing)
    geometric_shift = float(float(bottom_rec["t_mid"]) - float(top_rec["t_mid"]))
    geometric_sign = tilt_sign_from_shift(geometric_shift, typical_step)
    q["geometric_tilt_sign"] = int(geometric_sign)
    q["cross_layer_edge_length_sum"] = float(distance_sum)
    return q


def interval_quad_slots(q: Mapping[str, object]) -> Tuple[Tuple[int, int, str], ...]:
    return ((int(q["layer_a"]), int(q["i"]), "bottom"), (int(q["layer_b"]), int(q["j"]), "top"))


def deduplicate_interval_candidates(candidates: Sequence[dict]) -> List[dict]:
    best_by_vertices: Dict[Tuple[int, ...], dict] = {}
    for candidate in candidates:
        key = tuple(sorted((int(value) for value in candidate["indices"])))
        quality = (
            float(candidate.get("cross_layer_edge_length_sum", np.inf)),
            float(candidate.get("rectangle_score", np.inf)),
        )
        previous = best_by_vertices.get(key)
        if previous is None or quality < previous["interval_candidate_dedup_quality"]:
            candidate["interval_candidate_dedup_quality"] = quality
            best_by_vertices[key] = candidate
    return list(best_by_vertices.values())


def interval_candidate_priority(q: Mapping[str, object]) -> tuple:
    """Rank candidates by cross-layer distance, then rectangularity."""
    return (
        float(q.get("cross_layer_edge_length_sum", np.inf)),
        float(q.get("rectangle_score", np.inf)),
        int(q.get("layer_a", -1)),
        int(q.get("layer_b", -1)),
        int(q.get("i", -1)),
        int(q.get("j", -1)),
        tuple(int(value) for value in q.get("indices", [])),
    )


def layer_pair_topology_gap_metrics(quads: Sequence[Mapping[str, object]]) -> dict:
    grouped: Dict[Tuple[int, int], List[Mapping[str, object]]] = {}
    for q in quads:
        grouped.setdefault(_quad_pair(q), []).append(q)
    total_penalty = 0
    total_discontinuities = 0
    total_disconnected_runs = 0
    total_boundary_distance = 0
    pair_metrics: Dict[str, dict] = {}
    for pair, group in sorted(grouped.items()):
        ordered = sorted(
            group, key=lambda q: (int(q["i"]), int(q["j"]), float(q.get("topology_t_center", 0.0)))
        )
        penalty = 0
        discontinuities = 0
        disconnected_runs = 0
        boundary_distance = 0
        run_start = 0
        for run_end in range(1, len(ordered) + 1):
            at_end = run_end == len(ordered)
            if not at_end:
                left = ordered[run_end - 1]
                right = ordered[run_end]
                di = int(right["i"]) - int(left["i"])
                dj = int(right["j"]) - int(left["j"])
                if not (di > GAP_REPAIR_MAX_LOCAL_INDEX_STEP and dj > GAP_REPAIR_MAX_LOCAL_INDEX_STEP):
                    continue
                disconnected_runs += 1
            run = ordered[run_start:run_end]
            for gap_position, (left, right) in enumerate(zip(run[:-1], run[1:])):
                di = int(right["i"]) - int(left["i"])
                dj = int(right["j"]) - int(left["j"])
                if di == 1 and dj == 1:
                    continue
                if di <= 0 or dj <= 0:
                    local_penalty = 1 + abs(di) + abs(dj)
                else:
                    local_penalty = max(di, dj) - 1 + abs(di - dj)
                if local_penalty <= 0:
                    continue
                distance_to_boundary = min(gap_position + 1, len(run) - gap_position - 1)
                penalty += int(local_penalty)
                discontinuities += 1
                boundary_distance += int(local_penalty * distance_to_boundary)
            run_start = run_end
        key = f"{pair[0]}:{pair[1]}"
        pair_metrics[key] = {
            "penalty": int(penalty),
            "discontinuities": int(discontinuities),
            "disconnected_runs": int(disconnected_runs),
            "boundary_distance": int(boundary_distance),
            "num_quads": int(len(ordered)),
        }
        total_penalty += int(penalty)
        total_discontinuities += int(discontinuities)
        total_disconnected_runs += int(disconnected_runs)
        total_boundary_distance += int(boundary_distance)
    return {
        "penalty": int(total_penalty),
        "discontinuities": int(total_discontinuities),
        "disconnected_runs": int(total_disconnected_runs),
        "boundary_distance": int(total_boundary_distance),
        "pairs": pair_metrics,
    }


def select_interval_quads(pts_xy: np.ndarray, candidates: Sequence[dict], layer_edges=None) -> Tuple[List[dict], dict]:
    """Distance-first selection followed by local tilt-island reorientation.

    Rank by measured cross-edge distance sum, then stable geometry tie-breaks.
    Only a one/two-cell run bounded by holes or a proven strip endpoint may flip;
    repeat local detection and distance-ordered refill until stable. This greedy
    selection is not a global minimum of the entire mesh's total edge length.
    """
    deduplicated_candidates = deduplicate_interval_candidates(candidates)
    low, high = QUAD_INTERNAL_ANGLE_RANGE_DEG
    valid = []
    for q in deduplicated_candidates:
        angles = quad_angles_deg(q['pts'])
        if min(angles) >= low-EPS and max(angles) <= high+EPS:
            q = dict(q)
            q['cross_layer_edge_length_sum'] = float(
                np.linalg.norm(q['pts'][3]-q['pts'][0]) + np.linalg.norm(q['pts'][2]-q['pts'][1]))
            valid.append(q)
    angle_rejected = len(deduplicated_candidates)-len(valid)
    deduplicated_candidates = valid
    unique_candidates, removed_containing_points = remove_quads_containing_nonvertex_points(
        deduplicated_candidates, pts_xy
    )
    selected: List[dict] = []
    overlap_cell_size = max(2.5 * estimate_nn_spacing(pts_xy), EPS)
    spatial = _QuadSpatialIndex(overlap_cell_size)
    occupied_slots: set[Tuple[int, int, str]] = set()
    point_tree = cKDTree(np.asarray(pts_xy, dtype=float))
    rejected_occupied = 0
    rejected_overlap = 0
    rejected_contained_point = 0
    overlap_exact_comparisons = 0

    def try_add(q: dict, stage: str) -> bool:
        nonlocal rejected_occupied, rejected_overlap, overlap_exact_comparisons
        nonlocal rejected_contained_point
        contained_point_ids = set(nonvertex_points_inside_quad(q, pts_xy, point_tree))
        if contained_point_ids:
            rejected_contained_point += 1
            return False
        slots = interval_quad_slots(q)
        if any((slot in occupied_slots for slot in slots)):
            rejected_occupied += 1
            return False
        for selected_q in spatial.neighbors(q):
            overlap_exact_comparisons += 1
            if quad_overlap_area(q, selected_q) > 0.0:
                rejected_overlap += 1
                return False
        q["selection_stage"] = str(stage)
        q["post_formation_fill"] = False
        selected.append(q)
        spatial.add(q)
        occupied_slots.update(slots)
        return True

    for q in sorted(unique_candidates, key=interval_candidate_priority):
        try_add(q, "distance_first")
    selected, isolated_tilt_meta = reorient_and_refill_until_stable(
        pts_xy, selected, unique_candidates, layer_edges=layer_edges
    )
    selected, postselection_removed_containing_points = remove_quads_containing_nonvertex_points(
        selected, pts_xy
    )
    removed_containing_points.extend(postselection_removed_containing_points)
    _sort_and_number_quads(selected)
    return (
        selected,
        {
            "mesh_selection_rule": "distance_sum_first_then_local_triangle_gap_tilt_reorientation",
            "num_interval_candidates_removed_by_all_vertex_angles": angle_rejected,
            "quad_all_vertex_angle_range_deg": list(QUAD_INTERNAL_ANGLE_RANGE_DEG),
            "num_unique_valid_interval_candidates": int(len(unique_candidates)),
            "num_interval_candidates_removed_by_contained_point": int(len(removed_containing_points)),
            "num_candidates_rejected_by_occupied_side": int(rejected_occupied),
            "num_candidates_rejected_by_overlap": int(rejected_overlap),
            "num_candidates_rejected_by_contained_point": int(rejected_contained_point),
            "num_exact_overlap_comparisons": int(overlap_exact_comparisons),
            "overlap_spatial_bucket_size": float(overlap_cell_size),
            **isolated_tilt_meta,
            "final_layer_pair_gap_metrics": layer_pair_topology_gap_metrics(selected),
        },
    )


def collect_nearby_interval_quads(
    pts_xy: np.ndarray, layers: Sequence[dict], atom_spacing: float,
    target_quad_angle_deg: float, candidate_rejection_counts: Optional[Dict[str, int]] = None,
) -> Tuple[List[dict], dict]:
    """Enumerate all nearby interval pairs satisfying the physical radius bound.

    If each cross-layer edge is at most R, the midpoint distance is also at
    most R. Thus the radius query is complete for this constraint, unlike a
    fixed number of neighboring layers or nearest candidates.
    """
    all_records = layer_interval_records(pts_xy, layers)
    records = [r for r in all_records if not r.get('layer_interval_length_outlier', False)]
    groups = {}
    for rec in records:groups.setdefault(rec.get('direction_class'), []).append(rec)
    candidates=[];comparisons=0
    radius=QUAD_MAX_CROSS_LAYER_DISTANCE_RATIO * max(atom_spacing, EPS)
    for group in groups.values():
        midpoints=np.array([pts_xy[list(r['indices'])].mean(axis=0) for r in group])
        if not len(group):continue
        for a,b in sorted(cKDTree(midpoints).query_pairs(radius)):
            first,second=group[a],group[b]
            if first['layer_id']==second['layer_id']:continue
            comparisons+=1
            ia,ib=list(first['indices']),list(second['indices'])
            distance=float(np.linalg.norm(pts_xy[ia[0]]-pts_xy[ib[0]])+np.linalg.norm(pts_xy[ia[1]]-pts_xy[ib[1]]))
            q=make_quad_record_from_interval_records(pts_xy,first,second,atom_spacing,
                target_quad_angle_deg,distance,candidate_rejection_counts=candidate_rejection_counts)
            if q is not None:candidates.append(q)
    # All selection and repair stages must share this admissible candidate pool.
    # Reject real intersections; proximity to a terminated layer is not a veto.
    from layer_adjacency import filter_nonadjacent_layer_quads
    candidates, adjacency_rejections = filter_nonadjacent_layer_quads(pts_xy, layers, candidates)
    retained_edges = [(int(a), int(b)) for layer in layers
                      for a, b in zip(layer["indices"][:-1], layer["indices"][1:])]
    quads,meta=select_interval_quads(pts_xy,candidates,layer_edges=retained_edges)
    meta.update(local_layer_adjacency_rule='observed_segments_only_no_endpoint_proximity_veto',
                layer_terminal_support='none',
                num_candidates_rejected_by_layer_adjacency=len(adjacency_rejections),
                layer_adjacency_rejections=adjacency_rejections)
    meta.update(interval_candidate_index='complete_midpoint_radius_query',
                num_layer_intervals=len(all_records),num_eligible_layer_intervals=len(records),
                num_layer_interval_length_outliers=len(all_records)-len(records),
                num_interval_comparisons=comparisons,candidate_radius=float(radius),
                candidate_count_cap=None,
                shape_preference='local_shape_tiebreak_after_distance_sum_without_tilt')
    return quads,meta


def _first_finite_layer_value(layers, key, fallback_key=None):
    values = (float(layer.get(key, layer.get(fallback_key, np.nan))) for layer in layers)
    return next((value for value in values if np.isfinite(value)), np.nan)


def _direction_summary_metadata(layer):
    orientation = _orientation_metadata(layer)
    orientation.pop("orientation_dbscan_eps")
    return {
        "fraction_threshold": float(
            layer.get("direction_class_filter_min_fraction", LOCAL_DIRECTION_CLASS_MIN_FRACTION)
        ),
        "fallback_to_dominant": bool(layer.get("direction_class_fallback_to_dominant", False)),
        "cluster_feature": str(layer.get("direction_cluster_feature", "")),
        **{
            key if key.startswith("orientation_dbscan_") else key.removeprefix("orientation_"): value
            for key, value in orientation.items()
        },
        "filter_status": str(layer.get("direction_class_filter_status", "")),
    }


def _direction_class_rows(layers, tangent, num_points):
    class_ids = sorted(
        {
            int(layer["direction_class"])
            for layer in layers
            if layer.get("direction_class") is not None and np.isfinite(float(layer["direction_class"]))
        }
    )
    if not class_ids:
        return [
            {
                "direction_class": 0,
                "angle_deg": float(np.mod(np.degrees(np.arctan2(tangent[1], tangent[0])), 180.0)),
                "num_layers": len(layers),
                "num_points": num_points,
                "fraction": 1.0,
                "angle_fraction": 1.0,
                "raw_fraction": 1.0,
                **_direction_summary_metadata({}),
                "cluster_feature": "global_single_direction",
                "filter_status": "global_single_direction",
            }
        ]
    rows = []
    for class_id in class_ids:
        group = [layer for layer in layers if layer.get("direction_class") == class_id]
        rows.append(
            {
                "direction_class": class_id,
                "angle_deg": _first_finite_layer_value(group, "direction_class_angle_deg"),
                "num_layers": len(group),
                "num_points": max(
                    int(
                        layer.get(
                            "direction_class_layered_num_points", layer.get("direction_class_num_points", 0)
                        )
                    )
                    for layer in group
                ),
                "fraction": _first_finite_layer_value(
                    group, "direction_class_layered_fraction", "direction_class_fraction"
                ),
                "angle_fraction": _first_finite_layer_value(group, "direction_class_fraction"),
                "raw_fraction": _first_finite_layer_value(group, "direction_class_raw_fraction"),
                **_direction_summary_metadata(group[0]),
            }
        )
    return rows


def build_consistent_tilt_quads(
    pts_xy: np.ndarray,
    *,
    min_layer_atoms: Optional[int] = None,
    target_quad_angle_deg: float = 90.0,
    use_multi_orientation: bool = USE_MULTI_ORIENTATION,
) -> Tuple[List[dict], List[dict], dict]:
    min_layer_atoms_resolved = resolve_optional_positive_int(min_layer_atoms, "min_layer_atoms")
    candidate_rejection_counts: Dict[str, int] = {}
    target_quad_angle_deg = validate_target_quad_angle(target_quad_angle_deg)
    if not isinstance(use_multi_orientation, (bool, np.bool_)):
        raise ValueError("use_multi_orientation must be a boolean.")
    use_multi_orientation_resolved = bool(use_multi_orientation)
    if len(pts_xy) < 4:
        return ([], [], {"message": "not_enough_points", "min_layer_atoms": min_layer_atoms_resolved})
    atom_spacing = estimate_nn_spacing(pts_xy)
    layers, tangent, normal, layer_method = build_atomic_layers(
        pts_xy, use_multi_orientation=use_multi_orientation_resolved
    )
    initial_direction_class_ids = {
        int(layer["direction_class"])
        for layer in layers
        if layer.get("direction_class", None) is not None
        and np.isfinite(float(layer.get("direction_class", np.nan)))
    }
    multi_orientation_applied = bool(use_multi_orientation_resolved and len(initial_direction_class_ids) >= 2)
    num_layers_before_segment_merge = int(len(layers))
    layers, layer_segment_merges = merge_contiguous_layer_segments(
        pts_xy, layers, tangent, normal, atom_spacing
    )
    num_layers_after_segment_merge = int(len(layers))
    layers, final_continuity_audit, final_continuity_dropped_singletons = enforce_final_layer_continuity(
        pts_xy, layers, atom_spacing
    )
    num_layers_before_min_filter = int(len(layers))
    layers, layers_removed_by_min_filter = filter_layers_by_min_atom_count(layers, min_layer_atoms_resolved)
    layers, redundant_layer_point_pruning, redundant_layer_point_ids = (
        prune_redundant_points_between_short_layer_intervals(pts_xy, layers, atom_spacing)
    )
    num_edges_split_during_final_validation = int(
        sum((int(row["num_rejected_edges"]) for row in final_continuity_audit))
    )
    min_filter_meta = {
        "min_layer_atoms": min_layer_atoms_resolved,
        "num_layers_before_segment_merge": num_layers_before_segment_merge,
        "num_layers_after_segment_merge": num_layers_after_segment_merge,
        "num_layer_segment_merges": int(len(layer_segment_merges)),
        "layer_segment_merges": layer_segment_merges,
        "num_layers_after_final_layer_continuity": int(len(layers)),
        "num_edges_split_during_final_layer_validation": num_edges_split_during_final_validation,
        "final_layer_continuity_audit": final_continuity_audit,
        "final_layer_continuity_dropped_singleton_point_ids": final_continuity_dropped_singletons,
        "num_layers_before_min_atom_filter": num_layers_before_min_filter,
        "num_layers_removed_by_min_atom_filter": int(len(layers_removed_by_min_filter)),
        "layers_removed_by_min_atom_filter": layers_removed_by_min_filter,
        "num_redundant_layer_points_pruned": int(len(redundant_layer_point_ids)),
        "redundant_layer_point_ids": redundant_layer_point_ids,
        "redundant_layer_point_pruning": redundant_layer_point_pruning,
    }
    if len(layers) < 2:
        return ([], layers, {"message": "not_enough_layers", "layer_method": layer_method, **min_filter_meta})
    layers = annotate_layer_continuity(pts_xy, layers, atom_spacing)
    layers = annotate_half_layers(layers)
    quads, global_interval_meta = collect_nearby_interval_quads(
        pts_xy, layers, atom_spacing, float(target_quad_angle_deg), candidate_rejection_counts
    )
    unique = []
    seen = set()
    for q in quads:
        key = _quad_key(q)
        if key in seen:
            continue
        seen.add(key)
        unique.append(q)
    _sort_and_number_quads(unique)
    unique, removed_by_contained_point = remove_quads_containing_nonvertex_points(unique, pts_xy)
    unique, removed_by_overlap = remove_overlapping_quads(unique)
    # A one-to-many edge is retained when it belongs to a coherent strip.  The
    # production correction now targets only short tilt islands beside explicit
    # triangular gaps; the older global fan removal remains audit-only.
    _fan_filtered, cross_layer_fan_meta = remove_nonmanifold_cross_layer_fans(unique, pts_xy)
    _sort_and_number_quads(unique)
    direction_class_rows = _direction_class_rows(layers, tangent, len(pts_xy))
    meta = {
        "message": "ok",
        "layer_method": layer_method,
        "num_points": int(len(pts_xy)),
        "num_layers": int(len(layers)),
        "num_direction_classes": int(len(direction_class_rows)),
        "direction_class_rows": direction_class_rows,
        "direction_class_method": str(layers[0].get("direction_class_method", "global_single_direction")),
        "direction_cluster_feature": str(
            layers[0].get("direction_cluster_feature", "cosine_sine_of_double_nearest_neighbor_axis_angle")
        ),
        "direction_class_assignment_policy": str(
            layers[0].get("direction_class_assignment_policy", "global_single_direction")
        ),
        "orientation_spatial_partition_applied": bool(
            layers[0].get("orientation_spatial_partition_applied", False)
        ),
        "orientation_spatial_classifier": str(
            layers[0].get("orientation_spatial_classifier", "single_orientation")
        ),
        **min_filter_meta,
        "num_quads": int(len(unique)),
        **global_interval_meta,
        "final_layer_pair_gap_metrics": layer_pair_topology_gap_metrics(unique),
        "num_quads_removed_by_overlap": int(len(removed_by_overlap)),
        "cross_layer_fan_audit_only": True,
        "cross_layer_correspondence_rule": "observed_layer_segments_and_constraint_edge_hole_repair",
        "cross_layer_correspondence_selection": "distance_sum_first_then_short_island_or_strip_boundary_repair",
        "num_nonmanifold_cross_layer_fan_vertices": int(
            cross_layer_fan_meta["num_fan_vertices"]
        ),
        "num_cross_layer_edges_rejected_by_fan_rule": int(
            cross_layer_fan_meta["num_rejected_cross_layer_edges"]
        ),
        "num_quads_removed_by_cross_layer_fan_rule": 0,
        "num_quads_that_global_fan_rule_would_remove": int(
            cross_layer_fan_meta["num_removed_quads"]
        ),
        "cross_layer_fan_vertices": cross_layer_fan_meta["fan_vertices"],
        "quads_removed_by_cross_layer_fan_rule": [],
        "quads_flagged_by_global_fan_audit": cross_layer_fan_meta["removed_quads"],
        "layer_continuity_max_distance_ratio": float(SAME_LAYER_MAX_DISTANCE_RATIO),
        "layer_continuity_max_angle_deviation_deg": float(SAME_LAYER_MAX_ANGLE_DEVIATION_DEG),
        "quad_candidate_rejection_counts": {
            str(key): int(value) for key, value in sorted(candidate_rejection_counts.items())
        },
        "num_post_formation_fill_quads_final": int(
            sum((bool(q.get("post_formation_fill", False)) for q in unique))
        ),
        "num_quads_removed_by_contained_atom_point": int(len(removed_by_contained_point)),
        "atom_spacing_nn_median": float(atom_spacing),
        "quad_max_cross_layer_distance_ratio": float(QUAD_MAX_CROSS_LAYER_DISTANCE_RATIO),
        "quad_min_cross_layer_normal_projection_ratio": float(QUAD_MIN_CROSS_LAYER_NORMAL_RATIO),
        "layer_projection_dbscan_eps_factors": [
            float(value) for value in LAYER_PROJECTION_DBSCAN_EPS_FACTORS
        ],
        "layer_projection_dbscan_min_samples": int(LAYER_PROJECTION_DBSCAN_MIN_SAMPLES),
        "layer_projection_noise_assign_factor": float(LAYER_PROJECTION_NOISE_ASSIGN_FACTOR),
        "target_quad_angle_deg": float(target_quad_angle_deg),
        "use_multi_orientation": bool(use_multi_orientation_resolved),
        "multi_orientation_applied": bool(multi_orientation_applied),
        "orientation_mode": "linear_spatial_multi_orientation_regions"
        if multi_orientation_applied
        else "global_single_orientation",
        "near_orthogonal_tilt_deadzone_factor": float(NEAR_ORTHOGONAL_TILT_DEADZONE_FACTOR),
        "tangent_x": float(tangent[0]),
        "tangent_y": float(tangent[1]),
        "normal_x": float(normal[0]),
        "normal_y": float(normal[1]),
    }
    return (unique, layers, meta)


def quads_to_dataframe(quads: List[dict]) -> pd.DataFrame:
    rows = []
    for idx, q in enumerate(quads):
        row = {"quad_id": int(q.get("quad_id", idx))}
        row.update({f"point_id_{i + 1}": int(v) for i, v in enumerate(q["indices"])})
        row.update({f"x{i + 1}": float(v) for i, v in enumerate(np.asarray(q["pts"]).ravel())})
        rows.append(row)
    return pd.DataFrame(rows)


def layers_to_dataframe(layers: List[dict]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "layer_id": int(layer["layer_id"]),
                "point_indices": ";".join(map(str, layer["indices"])),
                "direction_class": layer.get("direction_class", np.nan),
                "single_layer_direction_x": float(layer.get("single_layer_direction_x", np.nan)),
                "single_layer_direction_y": float(layer.get("single_layer_direction_y", np.nan)),
            }
            for layer in layers
        ]
    )


def assign_point_quad_counts(points_df: pd.DataFrame, quads: List[dict]) -> pd.DataFrame:
    out = points_df.copy()
    counts = np.zeros(len(out), dtype=int)
    first_quad = np.full(len(out), -1, dtype=int)
    for q in quads:
        for idx in map(int, q["indices"]):
            counts[idx] += 1
            if first_quad[idx] < 0:
                first_quad[idx] = int(q["quad_id"])
    out["quad_count"] = counts
    out["first_quad_id"] = np.where(first_quad >= 0, first_quad, np.nan)
    return out


@dataclass
class QuadMeshResult:
    source_file: str
    points: pd.DataFrame
    quads: pd.DataFrame
    layers: pd.DataFrame
    meta: Dict[str, Any]
    points_xy: np.ndarray = field(repr=False)
    raw_quads: List[dict] = field(default_factory=list, repr=False)
    raw_layers: List[dict] = field(default_factory=list, repr=False)

    @property
    def num_points(self) -> int:
        return int(len(self.points))

    @property
    def num_layers(self) -> int:
        return int(len(self.layers))

    @property
    def num_quads(self) -> int:
        return int(len(self.quads))


def build_mesh_from_file(
    file_path: PathLike,
    *,
    require_quads: bool = True,
    dbscan_filter: bool = DBSCAN_OUTLIER_FILTER,
    dbscan_eps: Optional[float] = None,
    dbscan_eps_factor: float = DBSCAN_EPS_FACTOR,
    dbscan_min_samples: int = DBSCAN_MIN_SAMPLES,
    min_layer_atoms: Optional[int] = None,
    target_quad_angle_deg: float = 90.0,
    use_multi_orientation: bool = USE_MULTI_ORIENTATION,
) -> QuadMeshResult:
    file_path = Path(file_path)
    points_df = load_atom_coordinates_from_txt(file_path)
    points_df, dbscan_meta = filter_points_with_dbscan(
        points_df,
        enabled=dbscan_filter,
        eps=dbscan_eps,
        eps_factor=dbscan_eps_factor,
        min_samples=dbscan_min_samples,
    )
    pts_xy = points_df[["x", "y"]].to_numpy(dtype=float)
    quads, layers, meta = build_consistent_tilt_quads(
        pts_xy,
        min_layer_atoms=min_layer_atoms,
        target_quad_angle_deg=target_quad_angle_deg,
        use_multi_orientation=use_multi_orientation,
    )
    meta.update(dbscan_meta)
    if require_quads and (not quads):
        raise RuntimeError(f"No topology quads generated. Meta: {meta}")
    points_out = assign_point_quad_counts(points_df, quads) if quads else points_df.copy()
    if not quads:
        points_out["quad_count"] = 0
        points_out["first_quad_id"] = np.nan
    quads_df = quads_to_dataframe(quads) if quads else pd.DataFrame()
    layers_df = layers_to_dataframe(layers)
    return QuadMeshResult(
        source_file=str(file_path),
        points=points_out,
        quads=quads_df,
        layers=layers_df,
        meta=dict(meta),
        points_xy=pts_xy,
        raw_quads=quads,
        raw_layers=layers,
    )


__all__ = [
    "QuadMeshResult",
    "build_mesh_from_file",
]
