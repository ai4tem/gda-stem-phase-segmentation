"""Recover atomic layers and quadrilateral mesh cells from (y, x) column coordinates."""
from __future__ import annotations

import itertools
import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN
from sklearn.svm import SVC

from geometry_features import (
    LAYER_QUAD_VERTEX_ORDER, canonical_axis, is_convex_quad, layer_quad_order_indices,
    neighbor_edge_features, polygon_area as polygon_area_abs, polygon_signed_area as polygon_area_signed,
    quad_inner_angles_deg as quad_angles_deg, quad_side_lengths, rectangle_score,
)
from layer_adjacency import filter_nonadjacent_layer_quads

EPS = 1e-12
MAX_LAYER_DISTANCE = 1.6
MAX_LAYER_DEVIATION_DEG = 15.0
MAX_CROSS_LAYER_DISTANCE = 3.0
MIN_INTERVAL_RATIO = 0.75
MIN_ORIENTATION_POINTS = 12


@dataclass(frozen=True)
class MeshSettings:
    """The three settings that vary between analyzed fields."""
    orientation_tolerance_deg: float = 5.0
    min_domain_agreement: float = 0.85
    min_local_intervals: int = 5


def _quad_pair(q):
    return (int(q["layer_a"]), int(q["layer_b"]))


def _upward_normal(tangent):
    normal = np.array([-tangent[1], tangent[0]], dtype=float)
    return -normal if normal[1] < 0 else normal


def _quad_key(q):
    return tuple(sorted((int(value) for value in q.get("indices", []))))


def _sort_and_number_quads(quads):
    quads.sort(key=lambda q: (int(q["layer_a"]), int(q["layer_b"]), float(q["topology_t_center"])))
    for quad_id, q in enumerate(quads):
        q["quad_id"] = int(quad_id)


def _layer_tangent(layer):
    return canonical_axis(np.array([layer["single_layer_direction_x"], layer["single_layer_direction_y"]]))


def _layer_record(points, indices, tangent, normal):
    indices = np.asarray(indices, dtype=int)
    indices = indices[np.argsort(points[indices] @ tangent)]
    t, n = points[indices] @ tangent, points[indices] @ normal
    return {
        "indices": indices, "t": t, "n": n, "mean_n": float(n.mean()), "std_n": float(n.std()),
        "t_span": float(t.max() - t.min()), "single_layer_direction_x": float(tangent[0]),
        "single_layer_direction_y": float(tangent[1]),
    }


def _rebuild_layer(points, indices, tangent, normal, layer):
    rebuilt = _layer_record(points, np.unique(indices), tangent, normal)
    for key in ("direction_class", "direction_class_angle_deg"):
        if key in layer:
            rebuilt[key] = layer[key]
    return rebuilt


def _segment_from_layer(points, indices, layer):
    tangent = _layer_tangent(layer)
    segment = _rebuild_layer(points, indices, tangent, _upward_normal(tangent), layer)
    for key in ("single_layer_direction_x", "single_layer_direction_y"):
        segment[key] = layer[key]
    return segment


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


def estimate_nn_spacing(pts_xy: np.ndarray) -> float:
    spacing = median_nearest_neighbor_distance(pts_xy)
    return spacing if np.isfinite(spacing) else 1.0


def filter_points_with_dbscan(points):
    points = points.copy()
    points["original_point_id"] = points["point_id"]
    if len(points) >= 4:
        xy = points[["x", "y"]].to_numpy()
        radius = 2.0 * median_nearest_neighbor_distance(xy)
        if np.isfinite(radius) and radius > EPS:
            labels = DBSCAN(eps=radius, min_samples=3).fit_predict(xy)
            points["dbscan_label"] = labels
            keep = labels >= 0
            if 4 <= keep.sum() < len(points):
                points = points.loc[keep].reset_index(drop=True)
                points["point_id"] = np.arange(len(points))
    return points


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


def angle_distance_deg(a: float, b: float) -> float:
    diff = abs(float(a) - float(b)) % 180.0
    return min(diff, 180.0 - diff)


def axis_angle_from_vector_deg(v: np.ndarray) -> float:
    v = np.asarray(v, dtype=float)
    if float(np.linalg.norm(v)) < EPS:
        return np.nan
    return float(np.mod(np.degrees(np.arctan2(v[1], v[0])), 180.0))


def axis_vector_from_angle_deg(angle: float) -> np.ndarray:
    rad = math.radians(float(angle))
    return canonical_axis(np.asarray([math.cos(rad), math.sin(rad)], dtype=float))


def axis_angle_mean_deg(angles: np.ndarray, weights: np.ndarray | None = None) -> float:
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


def nearest_neighbor_axis_angles(pts_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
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


def _neighbor_pairs(points):
    _, neighbors = cKDTree(points).query(points, k=min(7, len(points)))
    return {tuple(sorted((i, int(j)))) for i, row in enumerate(neighbors) for j in row[1:] if i != j}


def candidate_tangents_from_pair_vectors(points):
    pca_angle = axis_angle_from_vector_deg(principal_axis_from_points(points))
    candidates = [pca_angle, (pca_angle + 90.0) % 180.0]
    angles, weights = [], []
    for i, j in _neighbor_pairs(points):
        delta = points[j] - points[i]
        distance = np.linalg.norm(delta)
        if distance >= EPS:
            angles.append(axis_angle_from_vector_deg(delta))
            weights.append(1.0 / max(distance, EPS))
    if angles:
        angles, weights = np.asarray(angles), np.asarray(weights)
        hist, edges = np.histogram(angles, bins=np.arange(0, 182.5, 2.5), weights=weights)
        limit = 8 if len(points) > 1000 else 18
        for k in np.argsort(hist)[::-1]:
            if hist[k] <= 0:
                continue
            mask = (angles >= edges[k]) & (angles < edges[k + 1])
            theta, w = np.deg2rad(2.0 * angles[mask]), weights[mask]
            angle = 0.5 * np.degrees(np.arctan2(np.sum(w * np.sin(theta)), np.sum(w * np.cos(theta)))) % 180
            if all(angle_distance_deg(angle, old) > 4.0 for old in candidates):
                candidates.append(angle)
            if len(candidates) >= limit:
                break
    return [axis_vector_from_angle_deg(angle) for angle in candidates]


def _continuous(features):
    return (features["neighbor_distance_ratio"] <= MAX_LAYER_DISTANCE
            and features["neighbor_angle_deviation_deg"] <= MAX_LAYER_DEVIATION_DEG)


def direction_support_score(
    pts_xy: np.ndarray, tangent: np.ndarray, atom_spacing: float
) -> tuple[int, float]:
    pts_xy = np.asarray(pts_xy, dtype=float)
    if len(pts_xy) < 2:
        return (0, 0.0)
    tangent = canonical_axis(tangent)
    spacing = max(float(atom_spacing), EPS)
    pairs = _neighbor_pairs(pts_xy)
    count = 0
    weight = 0.0
    for i, j in pairs:
        features = neighbor_edge_features(pts_xy[int(i)], pts_xy[int(j)], tangent, spacing)
        if not _continuous(features):
            continue
        count += 1
        distance_ratio = float(features["neighbor_distance_ratio"])
        angle_ratio = float(features["neighbor_angle_deviation_deg"]) / max(
            MAX_LAYER_DEVIATION_DEG, EPS
        )
        weight += 1.0 / max(distance_ratio + angle_ratio, EPS)
    return (int(count), float(weight))


def group_points_by_projection(points, tangent, spacing, radius):
    normal = _upward_normal(canonical_axis(tangent))
    projection = points @ normal
    labels = DBSCAN(eps=radius, min_samples=2).fit_predict(projection[:, None])
    cluster_ids = sorted(set(labels) - {-1})
    if cluster_ids:
        centers = np.array([projection[labels == k].mean() for k in cluster_ids])
        for idx in np.flatnonzero(labels < 0):
            distances = np.abs(centers - projection[idx])
            nearest = np.argmin(distances)
            if distances[nearest] <= 1.1 * spacing:
                labels[idx] = cluster_ids[nearest]
    cluster_ids.sort(key=lambda k: projection[labels == k].mean())
    return [np.flatnonzero(labels == k) for k in cluster_ids], np.count_nonzero(labels < 0)


def split_group_into_directional_chains(
    pts_xy: np.ndarray, group: Sequence[int], tangent: np.ndarray, atom_spacing: float
) -> list[list[int]]:
    group = [int(x) for x in group]
    if len(group) < 2:
        return []
    tangent = canonical_axis(tangent)
    spacing = max(float(atom_spacing), EPS)
    order = sorted(group, key=lambda idx: float(pts_xy[int(idx)] @ tangent))
    chains: list[list[int]] = []

    def append_score(chain: Sequence[int], next_idx: int) -> float | None:
        prev_idx = int(chain[-1])
        if float(np.dot(pts_xy[int(next_idx)] - pts_xy[prev_idx], tangent)) <= EPS:
            return None
        features = neighbor_edge_features(pts_xy[prev_idx], pts_xy[int(next_idx)], tangent, spacing)
        if not _continuous(features):
            return None
        return float(
            features["neighbor_distance_ratio"]
            + features["neighbor_angle_deviation_deg"] / max(MAX_LAYER_DEVIATION_DEG, EPS)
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


def projection_layer_score(layers):
    if len(layers) < 2:
        return (-1, -1, -1, -1, -np.inf, -np.inf, -np.inf)
    lengths = [len(layer["indices"]) for layer in layers]
    capacity = sum(min(a, b) - 1 for a, b in zip(lengths, lengths[1:]))
    return (sum(lengths), int(np.median(lengths)), int(np.percentile(lengths, 75)), -len(layers),
            capacity, sum(layer["t_span"] for layer in layers), -sum(layer["std_n"] for layer in layers))


def build_layers_by_projection(points, direction=None):
    spacing = estimate_nn_spacing(points)
    axes = candidate_tangents_from_pair_vectors(points) if direction is None else [canonical_axis(direction)]
    best_key, best = None, ([], axes[0], _upward_normal(axes[0]))
    for axis in axes:
        tangent = canonical_axis(axis)
        support = direction_support_score(points, tangent, spacing)
        fixed = canonical_axis(tangent)
        normal = _upward_normal(fixed)
        for factor in (0.22, 0.28, 0.34, 0.42, 0.52, 0.62, 0.72, 0.82, 0.92):
            radius = max(factor * spacing, EPS)
            groups, noise = group_points_by_projection(points, tangent, spacing, radius)
            layers = [_layer_record(points, chain, fixed, normal) for group in groups
                      for chain in split_group_into_directional_chains(points, group, tangent, spacing)]
            layers.sort(key=lambda layer: layer["mean_n"])
            key = (*support, projection_layer_score(layers), -noise, -radius)
            if best_key is None or key > best_key:
                best_key, best = key, (layers, fixed, normal)
    return best if len(best[0]) >= 2 else ([], axes[0], _upward_normal(axes[0]))


def classify_points_by_nearest_neighbor_axis(points, tolerance_deg=MeshSettings.orientation_tolerance_deg):
    points = np.asarray(points, dtype=float)
    angles, weights = nearest_neighbor_axis_angles(points)
    valid = np.flatnonzero(np.isfinite(angles))
    if len(valid) < MIN_ORIENTATION_POINTS:
        return None
    theta = np.deg2rad(2.0 * angles[valid])
    eps = 2.0 * math.sin(math.radians(tolerance_deg))
    min_samples = max(MIN_ORIENTATION_POINTS, math.ceil(0.01 * len(valid)))
    raw = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(np.column_stack([np.cos(theta), np.sin(theta)]))
    groups = [valid[raw == label] for label in sorted(set(raw) - {-1})] or [valid]
    groups.sort(key=len, reverse=True)
    threshold = max(MIN_ORIENTATION_POINTS, math.ceil(0.25 * len(valid)))
    retained = ([group for group in groups if len(group) >= threshold] or groups[:1])[:4]
    families = sorted((axis_angle_mean_deg(angles[g], weights[g]), i, g) for i, g in enumerate(retained))
    centers = np.array([angle for angle, _, _ in families])
    if any(angle_distance_deg(a, b) < 7.5 for a, b in itertools.combinations(centers, 2)):
        return None

    seeds = np.full(len(points), -1, dtype=int)
    for label, (_, _, group) in enumerate(families):
        seeds[group] = label
    labels = np.zeros(len(points), dtype=int)
    agreement, boundaries = 1.0, []
    if len(families) > 1:
        mask = seeds >= 0
        center, scale = points.mean(axis=0), points.std(axis=0)
        scale = np.where(scale > EPS, scale, 1.0)
        xy = (points - center) / scale
        svm = SVC(C=1.0, kernel="linear", class_weight="balanced", decision_function_shape="ovo", random_state=42)
        svm.fit(xy[mask], seeds[mask])
        labels = svm.predict(xy)
        agreement = float(np.mean(labels[mask] == seeds[mask]))
        intercept = svm.intercept_ - np.sum(svm.coef_ * (center / scale), axis=1)
        boundaries = np.column_stack([svm.coef_ / scale, intercept]).tolist()
    counts = np.bincount(labels, minlength=len(centers))
    if min(counts) < MIN_ORIENTATION_POINTS:
        return None
    return {
        "labels": labels, "orientation_seed_labels": seeds, "centers": centers, "counts": counts,
        "raw_cluster_counts": np.array([len(g) for _, _, g in families]), "num_classes": len(centers),
        "angle_source": "axial_angle_dbscan_then_linear_spatial_svm",
        "orientation_dbscan_eps": eps, "orientation_dbscan_min_samples": min_samples,
        "orientation_dbscan_tolerance_deg": tolerance_deg, "orientation_spatial_svm_c": 1.0,
        "orientation_spatial_svm_training_agreement": agreement,
        "orientation_spatial_svm_boundary_coefficients_xyb": boundaries,
    }


def build_atomic_layers(points, settings):
    domains = classify_points_by_nearest_neighbor_axis(points, settings.orientation_tolerance_deg)
    if domains is None or domains["orientation_spatial_svm_training_agreement"] < settings.min_domain_agreement:
        return build_layers_by_projection(points)
    regions = []
    for label, angle in enumerate(domains["centers"]):
        indices = np.flatnonzero(domains["labels"] == label)
        layers, _, _ = build_layers_by_projection(points[indices], axis_vector_from_angle_deg(angle))
        if len(layers) < 2:
            continue
        for layer in layers:
            layer.update(indices=indices[layer["indices"]], direction_class=label, direction_class_angle_deg=float(angle))
        regions.append((label, layers))
    if len(regions) == 1:
        label, _ = regions[0]
        angle = float(domains["centers"][label])
        layers, tangent, normal = build_layers_by_projection(points, axis_vector_from_angle_deg(angle))
        if len(layers) >= 2:
            for layer in layers:
                layer.update(direction_class=label, direction_class_angle_deg=angle)
            return layers, tangent, normal
    elif regions:
        dominant = int(np.argmax(domains["counts"]))
        tangent = axis_vector_from_angle_deg(domains["centers"][dominant])
        return [layer for _, group in regions for layer in group], tangent, _upward_normal(tangent)
    return build_layers_by_projection(points)


def _number_layers(layers):
    for i, layer in enumerate(layers):
        layer["layer_id"] = i
    return layers


def _merge_score(points, first, second, tangent, spacing):
    scores = []
    for tail, head in ((first, second), (second, first)):
        if head["t"][0] - tail["t"][-1] < -0.1 * spacing:
            continue
        a, b = points[tail["indices"][-1]], points[head["indices"][0]]
        if _continuous(neighbor_edge_features(a, b, tangent, spacing)):
            delta = b - a
            scores.append((np.linalg.norm(delta), abs(directed_angle_to_tangent_deg(delta, tangent))))
    return min(scores, default=None)


def merge_contiguous_layer_segments(points, layers, tangent, normal, spacing):
    groups = defaultdict(list)
    for layer in layers:
        groups[layer.get("direction_class")].append(layer)
    if len(groups) > 1:
        combined = []
        for _, group in sorted(groups.items()):
            axis = _layer_tangent(group[0])
            combined.extend(merge_contiguous_layer_segments(points, group, axis, _upward_normal(axis), spacing))
        return _number_layers(combined)

    working = sorted(layers, key=lambda layer: layer["mean_n"])
    while len(working) > 1:
        best = None
        for i, j in itertools.combinations(range(len(working)), 2):
            score = _merge_score(points, working[i], working[j], tangent, spacing)
            if score is not None:
                key = (*score, i, j)
                if best is None or key < best:
                    best = key
        if best is None:
            break
        _, _, i, j = best
        indices = np.concatenate([working[i]["indices"], working[j]["indices"]])
        merged = _rebuild_layer(points, indices, tangent, normal, working[i])
        working = [layer for k, layer in enumerate(working) if k not in (i, j)]
        working.append(merged)
        working.sort(key=lambda layer: layer["mean_n"])
    return _number_layers(working)


def enforce_final_layer_continuity(points, layers, spacing):
    rebuilt = []
    for layer in layers:
        tangent = _layer_tangent(layer)
        indices = sorted(layer["indices"], key=lambda idx: points[idx] @ tangent)
        breaks = [i for i, (a, b) in enumerate(zip(indices, indices[1:]), 1)
                  if not _continuous(neighbor_edge_features(points[a], points[b], tangent, spacing))]
        for segment in np.split(indices, breaks):
            if len(segment) >= 2:
                rebuilt.append(_segment_from_layer(points, segment, layer))
    rebuilt.sort(key=lambda layer: (layer.get("direction_class", -1), layer["mean_n"]))
    return _number_layers(rebuilt)


def robust_log_location_scale(values: Sequence[float]) -> tuple[float, float]:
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


def layer_interval_records(points, layers, min_local_intervals):
    records = []
    by_class, by_layer = defaultdict(list), defaultdict(list)
    for layer in layers:
        t = layer["t"]
        for i, (a, b) in enumerate(zip(layer["indices"], layer["indices"][1:])):
            length = float(np.linalg.norm(points[b] - points[a]))
            record = {"layer": layer, "i": i, "indices": (a, b), "length": length,
                      "t_mid": float(0.5 * (t[i] + t[i + 1]))}
            records.append(record)
            by_layer[layer["layer_id"]].append(record)
            by_class[layer.get("direction_class")].append(length)
    class_stats = {key: robust_log_location_scale(lengths) for key, lengths in by_class.items()}
    for group in by_layer.values():
        center, scale = class_stats[group[0]["layer"].get("direction_class")]
        if len(group) >= min_local_intervals:
            center, local_scale = robust_log_location_scale([r["length"] for r in group])
            scale = max(local_scale, scale)
        reference = float(np.exp(center))
        for rec in group:
            delta = np.log(max(rec["length"], EPS)) - center
            ratio = rec["length"] / max(reference, EPS)
            if scale <= EPS:
                z = 0.0 if abs(delta) <= EPS else np.inf
            else:
                z = abs(delta / scale)
            rec["reference"] = reference
            rec["ratio"] = ratio
            rec["outlier"] = z > 3.5 and (ratio < MIN_INTERVAL_RATIO or ratio > 1.0 / MIN_INTERVAL_RATIO)
    return records


def prune_short_intervals(points, layers, spacing, min_local_intervals):
    # Remove one redundant middle point per pass, then recompute the reference lengths.
    while True:
        records = layer_interval_records(points, layers, min_local_intervals)
        by_layer = defaultdict(list)
        for rec in records:
            by_layer[rec["layer"]["layer_id"]].append(rec)
        options = []
        for layer_id, intervals in by_layer.items():
            tangent = _layer_tangent(layers[layer_id])
            for left, right in zip(intervals, intervals[1:]):
                if not (left["ratio"] < MIN_INTERVAL_RATIO and right["ratio"] < MIN_INTERVAL_RATIO):
                    continue
                a, middle = left["indices"]
                _, b = right["indices"]
                bridge = np.linalg.norm(points[b] - points[a])
                ratio = bridge / max(np.median([left["reference"], right["reference"]]), EPS)
                if (MIN_INTERVAL_RATIO <= ratio <= 1.0 / MIN_INTERVAL_RATIO
                        and _continuous(neighbor_edge_features(points[a], points[b], tangent, spacing))):
                    options.append((abs(np.log(max(ratio, EPS))), layer_id, left["i"], middle))
        if not options:
            return records
        _, layer_id, _, middle = min(options)
        layer = layers[layer_id]
        retained = layer["indices"][layer["indices"] != middle]
        layers[layer_id] = _segment_from_layer(points, retained, layer)
        layers[layer_id]["layer_id"] = layer_id


def median_positive_or(values: np.ndarray, fallback: float) -> float:
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals) & (vals > EPS)]
    if len(vals) == 0:
        return float(max(fallback, EPS))
    return float(np.median(vals))


def _make_quad(points, first, second, spacing):
    top, bottom = (first, second) if first["layer"]["mean_n"] <= second["layer"]["mean_n"] else (second, first)
    a, b = top["indices"]
    d, c = bottom["indices"]
    ids = [a, b, c, d]
    if len(set(ids)) != 4:
        return None
    layer = top["layer"]
    axis = np.array([layer["single_layer_direction_x"], layer["single_layer_direction_y"]])
    order = layer_quad_order_indices(points[ids], axis)
    ids = [int(ids[i]) for i in order]
    if set(ids[:2]) != {a, b} or set(ids[2:]) != {c, d}:
        return None
    xy = points[ids]
    area = polygon_area_abs(xy)
    if area <= EPS or not is_convex_quad(xy):
        return None
    lengths, angles = quad_side_lengths(xy), quad_angles_deg(xy)
    if np.any(~np.isfinite(lengths)) or min(lengths) <= EPS or angles is None or not np.isfinite(angles).all():
        return None
    axis = canonical_axis(axis)
    normal = np.array([-axis[1], axis[0]])
    left_edge, right_edge = xy[3] - xy[0], xy[2] - xy[1]
    left, right = np.linalg.norm(left_edge), np.linalg.norm(right_edge)
    if max(left, right) / spacing > MAX_CROSS_LAYER_DISTANCE:
        return None
    if min(abs(left_edge @ normal), abs(right_edge @ normal)) / spacing < 0.5:
        return None
    step = np.median([median_positive_or(np.diff(r["layer"]["t"]), spacing) for r in (top, bottom)] + [spacing])
    shift = bottom["t_mid"] - top["t_mid"]
    sign = int(np.sign(shift)) if abs(shift) > 0.2 * max(step, EPS) else 0
    first_a, first_b = first["indices"]
    second_a, second_b = second["indices"]
    distance = np.linalg.norm(points[first_a] - points[second_a]) + np.linalg.norm(points[first_b] - points[second_b])
    return {
        "indices": ids, "pts": xy, "quad_vertex_order": LAYER_QUAD_VERTEX_ORDER,
        "layer_a": layer["layer_id"], "layer_b": bottom["layer"]["layer_id"],
        "i": top["i"], "j": bottom["i"], "topology_t_center": 0.5 * (top["t_mid"] + bottom["t_mid"]),
        "area": area, "long_len": max(lengths), "aspect": max(lengths) / (min(lengths) + EPS),
        "rectangle_score": rectangle_score(xy, angles=angles), "direction_class": layer.get("direction_class"),
        "geometric_tilt_sign": sign, "cross_layer_edge_length_sum": float(distance),
        "valid_angles": min(angles) >= 50.0 - EPS and max(angles) <= 130.0 + EPS,
    }


def collect_nearby_interval_quads(points, layers, records, spacing):
    # A bound on both cross-layer edges also bounds the distance between interval midpoints.
    groups = defaultdict(list)
    for rec in records:
        if not rec["outlier"]:
            groups[rec["layer"].get("direction_class")].append(rec)
    candidates = []
    for group in groups.values():
        midpoints = np.array([points[list(r["indices"])].mean(axis=0) for r in group])
        for i, j in sorted(cKDTree(midpoints).query_pairs(MAX_CROSS_LAYER_DISTANCE * spacing)):
            first, second = group[i], group[j]
            if first["layer"]["layer_id"] != second["layer"]["layer_id"]:
                q = _make_quad(points, first, second, spacing)
                if q is not None:
                    candidates.append(q)
    candidates, _ = filter_nonadjacent_layer_quads(points, layers, candidates)
    return candidates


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
    area1 = float(q1["area"])
    area2 = float(q2["area"])
    threshold = max(1e-6, 1e-8 * max(min(area1, area2), 1.0))
    return float(overlap) if overlap > threshold else 0.0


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


def _contains_other_atom(quad, points, tree):
    xy = quad["pts"]
    lower, upper = xy.min(axis=0), xy.max(axis=0)
    center = 0.5 * (lower + upper)
    radius = 0.5 * np.linalg.norm(upper - lower) + 1e-7
    for idx in tree.query_ball_point(center, radius):
        if idx in quad["indices"]:
            continue
        point = points[idx]
        if np.all(point > lower + 1e-7) and np.all(point < upper - 1e-7):
            if point_strictly_inside_convex_polygon(point, xy):
                return True
    return False


def _quad_edges(q):
    ids = q["indices"]
    return [tuple(sorted((a, b))) for a, b in zip(ids, ids[1:] + ids[:1])]


def triangular_mesh_gaps(quads, points, spacing, layer_edges):
    """Find empty triangular holes bounded by observed layer or cell edges."""
    neighbors, edge_counts = defaultdict(set), defaultdict(int)
    face_triples = set()
    tree = cKDTree(points)
    for q in quads:
        face_triples.update(itertools.combinations(sorted(q["indices"]), 3))
        for a, b in _quad_edges(q):
            edge_counts[a, b] += 1
    for a, b in layer_edges:
        edge_counts.setdefault(tuple(sorted((a, b))), 0)
    for a, b in edge_counts:
        neighbors[a].add(b)
        neighbors[b].add(a)

    gaps = []
    for a in sorted(neighbors):
        for b in sorted(v for v in neighbors[a] if v > a):
            for c in sorted(neighbors[a] & neighbors[b]):
                if c <= b or (a, b, c) in face_triples:
                    continue
                if max(edge_counts[a, b], edge_counts[a, c], edge_counts[b, c]) > 1:
                    continue
                tri = points[[a, b, c]]
                edges = np.roll(tri, -1, axis=0) - tri
                if max(np.linalg.norm(edge) for edge in edges) > 2.5 * spacing + EPS:
                    continue
                if 0.5 * abs(cross2d(tri[1] - tri[0], tri[2] - tri[0])) <= EPS:
                    continue
                center = tri.mean(axis=0)
                nearby = tree.query_ball_point(center, np.linalg.norm(tri - center, axis=1).max())
                others = [idx for idx in nearby if idx not in (a, b, c)]
                if others:
                    offsets = points[others, None, :] - tri[None, :, :]
                    sides = edges[:, 0] * offsets[:, :, 1] - edges[:, 1] * offsets[:, :, 0]
                    tol = 1e-10 * max(np.max(np.sum(edges**2, axis=1)), EPS)
                    if np.any(np.all(sides >= -tol, axis=1) | np.all(sides <= tol, axis=1)):
                        continue
                gaps.append((a, b, c))
    return gaps


def interval_quad_slots(q: Mapping[str, object]) -> tuple[tuple[int, int, str], ...]:
    return ((int(q["layer_a"]), int(q["i"]), "bottom"), (int(q["layer_b"]), int(q["j"]), "top"))


def deduplicate_interval_candidates(candidates):
    best = {}
    for q in candidates:
        key = _quad_key(q)
        score = (q["cross_layer_edge_length_sum"], q["rectangle_score"])
        if key not in best or score < best[key][0]:
            best[key] = (score, q)
    return [q for _, q in best.values()]


def interval_candidate_priority(q):
    return (q["cross_layer_edge_length_sum"], q["rectangle_score"], q["layer_a"], q["layer_b"],
            q["i"], q["j"], tuple(q["indices"]))


def consecutive_tilt_runs(quads):
    """Group consecutive, equally tilted cells in each strip."""
    pairs = defaultdict(list)
    for i, q in enumerate(quads):
        pairs[_quad_pair(q)].append(i)
    runs = []
    for pair, positions in sorted(pairs.items()):
        by_slot = {(quads[i]["i"], quads[i]["j"]): i for i in positions}
        visited = set()
        for start in positions:
            if start in visited:
                continue
            sign = quads[start]["geometric_tilt_sign"]
            pending, members = [start], []
            visited.add(start)
            while pending:
                i = pending.pop()
                q = quads[i]
                members.append(q)
                for step in (-1, 1):
                    neighbor = by_slot.get((q["i"] + step, q["j"] + step))
                    if neighbor is not None and neighbor not in visited and quads[neighbor]["geometric_tilt_sign"] == sign:
                        visited.add(neighbor)
                        pending.append(neighbor)
            if sign and len(members) <= 2:
                runs.append((pair, sign, members))
    return runs


def island_gap_eligibility(block, gaps, layer_edges, domains):
    ordered = sorted(block, key=lambda q: (q["i"], q["j"]))
    first, last = ordered[0], ordered[-1]
    a, b = first["indices"], last["indices"]
    ends = [{a[0], a[3]}, {b[1], b[2]}]
    hits = [{k for k, gap in enumerate(gaps) if edge.issubset(gap)} for edge in ends]
    if any(i != j for i in hits[0] for j in hits[1]):
        return True
    if not any(hits):
        return False
    degree = defaultdict(int)
    for a, b in layer_edges:
        degree[a] += 1
        degree[b] += 1
    left, right = [any(degree[v] == 1 for v in end) for end in ends]
    min_i, max_i, min_j, max_j = domains[_quad_pair(first)]
    left = left or first["i"] == min_i or first["j"] == min_j
    right = right or last["i"] == max_i or last["j"] == max_j
    return bool((hits[0] and right) or (hits[1] and left))


def _slots(quads):
    return {slot for q in quads for slot in interval_quad_slots(q)}


def _centers(quads):
    return np.array([q["pts"].mean(axis=0) for q in quads])


def _nearby_replacements(block, candidates, radius):
    centers = _centers(block)
    slots = _slots(block)
    vertices = {i for q in block for i in q["indices"]}
    choices = []
    for q in candidates:
        locality = float(np.linalg.norm(centers - q["pts"].mean(axis=0), axis=1).min())
        if locality > radius + EPS:
            continue
        shared = len(vertices.intersection(q["indices"]))
        if shared >= 2 or not slots.isdisjoint(interval_quad_slots(q)):
            choices.append((locality, -shared, q["cross_layer_edge_length_sum"], _quad_key(q), q))
    return [item[-1] for item in sorted(choices, key=lambda item: item[:-1])]


def _support_positions(working, source_positions, options, target_sign):
    # A flip at a boundary may also need to replace up to two adjacent, correctly tilted cells.
    occupied = defaultdict(list)
    for i, q in enumerate(working):
        if i not in source_positions:
            for slot in interval_quad_slots(q):
                occupied[slot].append(i)
    conflicts = [{i for slot in interval_quad_slots(q) for i in occupied[slot]} for q in options]
    if any(not group for group in conflicts):
        return set()
    return next((group for group in conflicts if len(group) <= 2
                 and all(working[i]["geometric_tilt_sign"] == target_sign for i in group)), set())


def _compatible_cells(cells):
    occupied = set()
    for i, q in enumerate(cells):
        slots = interval_quad_slots(q)
        if not occupied.isdisjoint(slots) or any(quad_overlap_area(q, other) > 0 for other in cells[:i]):
            return False
        occupied.update(slots)
    return True


def _best_replacement(block, fixed, candidates, points, spacing, layer_edges, gap_count):
    centers = _centers(block)
    center = centers.mean(axis=0)
    nearby = [q for q in fixed if np.linalg.norm(q["pts"].mean(axis=0) - center) <= 4.0 * spacing]
    before = len(triangular_mesh_gaps(nearby + block, points, spacing, layer_edges))
    fixed_edges = {edge for q in fixed for edge in _quad_edges(q)}
    best_score, best = None, None
    for size in (len(block), len(block) + 1):
        for combo in itertools.combinations(candidates, size):
            if not _compatible_cells(combo):
                continue
            new = list(combo)
            after = len(triangular_mesh_gaps(nearby + new, points, spacing, layer_edges))
            if after >= before or len(triangular_mesh_gaps(fixed + new, points, spacing, layer_edges)) >= gap_count:
                continue
            support = sum(edge in fixed_edges for q in combo for edge in _quad_edges(q))
            distance = sum(q["cross_layer_edge_length_sum"] for q in combo)
            shift = sum(np.linalg.norm(centers - q["pts"].mean(axis=0), axis=1).min() for q in combo)
            score = (-size, after, distance, -support, shift, tuple(sorted(_quad_key(q) for q in combo)))
            if best_score is None or score < best_score:
                best_score, best = score, new
    return best


def reorient_isolated_tilt_blocks(points, selected, candidates, spacing, layer_edges, domains):
    working = list(selected)
    gaps = triangular_mesh_gaps(working, points, spacing, layer_edges)
    runs = []
    for pair, sign, block in consecutive_tilt_runs(working):
        if island_gap_eligibility(block, gaps, layer_edges, domains):
            x, y = _centers(block).mean(axis=0)
            runs.append(((y, x, *pair), sign, [_quad_key(q) for q in block], block[0]["direction_class"]))
    flips = 0
    for _, sign, keys, domain in sorted(runs, key=lambda run: run[0]):
        positions = {_quad_key(q): i for i, q in enumerate(working)}
        if any(key not in positions for key in keys):
            continue
        source_positions = {positions[key] for key in keys}
        source = [working[i] for i in sorted(source_positions)]
        current_gaps = triangular_mesh_gaps(working, points, spacing, layer_edges)
        if not island_gap_eligibility(source, current_gaps, layer_edges, domains):
            continue
        opposite = [q for q in candidates if q["geometric_tilt_sign"] == -sign
                    and (domain is None or q["direction_class"] in (None, domain))]
        radius = 2.5 * spacing
        options = _nearby_replacements(source, opposite, radius)
        involved = source_positions | _support_positions(working, source_positions, options, -sign)
        block = [working[i] for i in sorted(involved)]
        fixed = [q for i, q in enumerate(working) if i not in involved]
        occupied = _slots(fixed)
        spatial = _QuadSpatialIndex(radius)
        for q in fixed:
            spatial.add(q)
        local = []
        for q in _nearby_replacements(block, opposite, radius):
            if occupied.isdisjoint(interval_quad_slots(q)) and not any(
                quad_overlap_area(q, other) > 0 for other in spatial.neighbors(q)
            ):
                local.append(q)
                if len(local) == 16:
                    break
        replacement = _best_replacement(block, fixed, local, points, spacing, layer_edges, len(current_gaps))
        if replacement is not None:
            working = fixed + replacement
            flips += 1
    _sort_and_number_quads(working)
    return working, flips


def select_interval_quads(points, layers, candidates, spacing):
    point_tree = cKDTree(points)
    permitted = []
    for q in deduplicate_interval_candidates(candidates):
        if not q["valid_angles"] or _contains_other_atom(q, points, point_tree):
            continue
        xy = q["pts"]
        q["cross_layer_edge_length_sum"] = float(np.linalg.norm(xy[3] - xy[0]) + np.linalg.norm(xy[2] - xy[1]))
        permitted.append(q)
    _sort_and_number_quads(permitted)
    ranked = sorted(permitted, key=interval_candidate_priority)
    layer_edges = [(a, b) for layer in layers for a, b in zip(layer["indices"], layer["indices"][1:])]
    domains = {}
    groups = defaultdict(list)
    for q in permitted:
        groups[_quad_pair(q)].append(q)
    for pair, group in groups.items():
        i, j = [q["i"] for q in group], [q["j"] for q in group]
        domains[pair] = (min(i), max(i), min(j), max(j))

    def fill(working, *, preserve_gaps):
        occupied = _slots(working)
        spatial = _QuadSpatialIndex(2.5 * spacing)
        for q in working:
            spatial.add(q)
        if preserve_gaps:
            gaps = len(triangular_mesh_gaps(working, points, spacing, layer_edges))
        for q in ranked:
            slots = interval_quad_slots(q)
            if not occupied.isdisjoint(slots) or any(quad_overlap_area(q, other) > 0 for other in spatial.neighbors(q)):
                continue
            if preserve_gaps:
                remaining = len(triangular_mesh_gaps(working + [q], points, spacing, layer_edges))
                if remaining > gaps:
                    continue
                gaps = remaining
            working.append(q)
            spatial.add(q)
            occupied.update(slots)

    working = []
    fill(working, preserve_gaps=False)
    initial_size = len(working)
    initial_gaps = len(triangular_mesh_gaps(working, points, spacing, layer_edges))
    # Each flip reduces the triangle count, and refill cannot increase it.
    for _ in range(initial_gaps + 1):
        working, flips = reorient_isolated_tilt_blocks(points, working, permitted, spacing, layer_edges, domains)
        if not flips:
            break
        fill(working, preserve_gaps=True)
    _sort_and_number_quads(working)
    return working, {
        "num_triangular_gaps_before_reorientation": initial_gaps,
        "num_triangular_gaps_after_reorientation": len(triangular_mesh_gaps(working, points, spacing, layer_edges)),
        "num_quads_added_by_reorientation": len(working) - initial_size,
    }


def build_consistent_tilt_quads(points, settings):
    if len(points) < 4:
        return [], [], {"message": "not_enough_points"}
    spacing = estimate_nn_spacing(points)
    layers, tangent, normal = build_atomic_layers(points, settings)
    layers = merge_contiguous_layer_segments(points, layers, tangent, normal, spacing)
    layers = enforce_final_layer_continuity(points, layers, spacing)
    if len(layers) < 2:
        return [], layers, {"message": "not_enough_layers"}
    records = prune_short_intervals(points, layers, spacing, settings.min_local_intervals)
    candidates = collect_nearby_interval_quads(points, layers, records, spacing)
    quads, repair = select_interval_quads(points, layers, candidates, spacing)
    # Keep the published ordering for cells tied at the same layer-pair midpoint.
    quads.sort(key=lambda q: (q["rectangle_score"], q["aspect"], q["long_len"], q["area"], q["topology_t_center"]))
    _sort_and_number_quads(quads)
    by_class = defaultdict(list)
    for layer in layers:
        by_class[layer.get("direction_class", 0)].append(layer)
    rows = [{"direction_class": label, "num_layers": len(group),
             "angle_deg": group[0].get("direction_class_angle_deg", axis_angle_from_vector_deg(tangent))}
            for label, group in sorted(by_class.items())]
    meta = {"message": "ok", "num_points": len(points), "num_layers": len(layers), "num_quads": len(quads),
            "num_direction_classes": len(rows), "direction_class_rows": rows, **repair}
    return quads, layers, meta


def quads_to_dataframe(quads: list[dict]) -> pd.DataFrame:
    rows = []
    for idx, q in enumerate(quads):
        row = {"quad_id": int(q.get("quad_id", idx))}
        row.update({f"point_id_{i + 1}": int(v) for i, v in enumerate(q["indices"])})
        row.update({f"x{i + 1}": float(v) for i, v in enumerate(np.asarray(q["pts"]).ravel())})
        rows.append(row)
    return pd.DataFrame(rows)


def layers_to_dataframe(layers: list[dict]) -> pd.DataFrame:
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


def assign_point_quad_counts(points_df: pd.DataFrame, quads: list[dict]) -> pd.DataFrame:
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
    meta: dict[str, Any]
    points_xy: np.ndarray = field(repr=False)
    raw_quads: list[dict] = field(default_factory=list, repr=False)
    raw_layers: list[dict] = field(default_factory=list, repr=False)

    @property
    def num_points(self) -> int:
        return int(len(self.points))

    @property
    def num_layers(self) -> int:
        return int(len(self.layers))

    @property
    def num_quads(self) -> int:
        return int(len(self.quads))


def build_mesh_from_file(file_path: str | Path, *, require_quads: bool = True,
                         settings: MeshSettings = MeshSettings()) -> QuadMeshResult:
    """Build a mesh from y,x coordinates in a CSV or a delimited text file."""
    source = load_atom_coordinates_from_txt(Path(file_path))
    points = filter_points_with_dbscan(source)
    xy = points[["x", "y"]].to_numpy(dtype=float)
    quads, layers, meta = build_consistent_tilt_quads(xy, settings)
    meta.update(dbscan_original_num_points=len(source), dbscan_removed_num_points=len(source) - len(points))
    if require_quads and not quads:
        raise RuntimeError(f"No topology quads generated. Meta: {meta}")
    return QuadMeshResult(source_file=str(file_path), points=assign_point_quad_counts(points, quads),
                          quads=quads_to_dataframe(quads), layers=layers_to_dataframe(layers), meta=meta,
                          points_xy=xy, raw_quads=quads, raw_layers=layers)


__all__ = ["MeshSettings", "QuadMeshResult", "build_mesh_from_file"]
