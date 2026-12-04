"""Recover atomic layers and quadrilateral mesh cells from (y, x) column coordinates."""
from __future__ import annotations

import itertools
import math
from collections import defaultdict
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Mapping, Sequence, TextIO

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import shapely
from sklearn.cluster import DBSCAN
from sklearn.svm import SVC

from geometry_features import (
    LAYER_QUAD_VERTEX_ORDER, canonical_axis, cross2d, filter_nonadjacent_layer_quads,
    is_convex_quad, layer_quad_order_indices,
    neighbor_edge_features, polygon_area as polygon_area_abs,
    quad_inner_angles_deg as quad_angles_deg, quad_side_lengths, rectangle_score,
)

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
    return tuple(sorted(q["indices"]))


def _quad_order(q):
    return q["layer_a"], q["layer_b"], q["topology_t_center"]


def _layer_tangent(layer):
    return canonical_axis(np.array([layer["single_layer_direction_x"], layer["single_layer_direction_y"]]))


def _layer_record(points, indices, tangent, normal):
    indices = np.asarray(indices, dtype=int)
    indices = indices[np.argsort(points[indices] @ tangent)]
    t, n = points[indices] @ tangent, points[indices] @ normal
    return {
        "indices": indices, "t": t, "mean_n": float(n.mean()), "std_n": float(n.std()),
        "t_span": float(t.max() - t.min()), "single_layer_direction_x": float(tangent[0]),
        "single_layer_direction_y": float(tangent[1]),
    }


def _segment_from_layer(points, indices, layer, axis=None):
    tangent = _layer_tangent(layer) if axis is None else axis
    rebuilt = {**layer, **_layer_record(points, np.unique(indices), tangent, _upward_normal(tangent))}
    if axis is None:
        rebuilt["single_layer_direction_x"] = layer["single_layer_direction_x"]
        rebuilt["single_layer_direction_y"] = layer["single_layer_direction_y"]
    return rebuilt


def load_atom_coordinates_from_txt(file_path: str | Path | TextIO) -> pd.DataFrame:
    rows = pd.read_csv(file_path, sep=r"[\s,;]+", engine="python", comment="#", header=None)
    if rows.shape[1] < 2:
        raise ValueError("Coordinate files require at least two columns in y, x order.")
    if rows.iloc[0, :2].tolist() == ["y", "x"]:
        rows = rows.iloc[1:].reset_index(drop=True)
    xy = rows.iloc[:, :2].apply(pd.to_numeric, errors="coerce").dropna().astype(float)
    if xy.empty:
        raise ValueError("No numeric atom coordinates found.")
    xy.columns = ["y", "x"]
    xy = xy[np.isfinite(xy).all(axis=1)].rename_axis("source_row").reset_index()
    xy = xy.sort_values(["y", "x"], kind="mergesort", ignore_index=True)
    xy.insert(0, "point_id", np.arange(len(xy)))
    return xy


def _positive_median(values, fallback):
    values = np.asarray(values)
    valid = values[np.isfinite(values) & (values > EPS)]
    return float(np.median(valid)) if valid.size else fallback


def _spacing(points, fallback=1.0):
    if len(points) < 2:
        return fallback
    distances, _ = cKDTree(points).query(points, k=2)
    return _positive_median(distances[:, 1], fallback)


def filter_points_with_dbscan(points):
    points = points.copy()
    points["original_point_id"] = points["point_id"]
    if len(points) >= 4:
        xy = points[["x", "y"]].to_numpy()
        radius = 2.0 * _spacing(xy, np.nan)
        if np.isfinite(radius) and radius > EPS:
            labels = DBSCAN(eps=radius, min_samples=3).fit_predict(xy)
            points["dbscan_label"] = labels
            keep = labels >= 0
            if 4 <= keep.sum() < len(points):
                points = points.loc[keep].reset_index(drop=True)
                points["point_id"] = np.arange(len(points))
    return points


def principal_axis_from_points(points):
    try:
        _, _, vh = np.linalg.svd(points - points.mean(axis=0), full_matrices=False)
        return canonical_axis(vh[0])
    except np.linalg.LinAlgError:
        return canonical_axis(points[-1] - points[0])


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


def _mean_axis(angles, weights):
    doubled = np.deg2rad(2.0 * angles)
    sine, cosine = np.sum(weights * np.sin(doubled)), np.sum(weights * np.cos(doubled))
    if abs(sine) <= EPS and abs(cosine) <= EPS:
        return float(angles.mean() % 180)
    return float(0.5 * np.degrees(np.arctan2(sine, cosine)) % 180)


def nearest_neighbor_axis_angles(points):
    angles = np.full(len(points), np.nan)
    weights = np.zeros(len(points))
    if len(points) >= 2:
        distances, indices = cKDTree(points).query(points, k=2)
        d = distances[:, 1]
        valid = np.flatnonzero(np.isfinite(d) & (d > EPS))
        offsets = points[indices[valid, 1]] - points[valid]
        angles[valid] = np.degrees(np.arctan2(offsets[:, 1], offsets[:, 0])) % 180
        weights[valid] = 1.0 / d[valid]
    return angles, weights


def _neighbor_pairs(points):
    _, neighbors = cKDTree(points).query(points, k=min(7, len(points)))
    return {tuple(sorted((i, int(j)))) for i, row in enumerate(neighbors) for j in row[1:] if i != j}


def candidate_tangents_from_pair_vectors(points, pairs):
    pca_angle = axis_angle_from_vector_deg(principal_axis_from_points(points))
    candidates = [pca_angle, (pca_angle + 90.0) % 180.0]
    angles, weights = [], []
    for i, j in pairs:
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


def _edge_cost(a, b, tangent, spacing):
    features = neighbor_edge_features(a, b, tangent, spacing)
    distance, angle = features["neighbor_distance_ratio"], features["neighbor_angle_deviation_deg"]
    if distance <= MAX_LAYER_DISTANCE and angle <= MAX_LAYER_DEVIATION_DEG:
        return distance + angle / MAX_LAYER_DEVIATION_DEG
    return np.inf


def direction_support_score(points, pairs, tangent, spacing):
    tangent = canonical_axis(tangent)
    costs = (_edge_cost(points[i], points[j], tangent, spacing) for i, j in pairs)
    weights = [1.0 / max(cost, EPS) for cost in costs if np.isfinite(cost)]
    return len(weights), sum(weights)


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


def split_group_into_directional_chains(points, group, tangent, spacing):
    tangent = canonical_axis(tangent)
    chains = []
    for idx in sorted(group, key=lambda i: points[i] @ tangent):
        def advance(chain):
            return (points[idx] - points[chain[-1]]) @ tangent

        nearest = sorted(chains, key=advance)[:8]
        best, best_cost = None, np.inf
        for chain in nearest:
            if advance(chain) > EPS:
                cost = _edge_cost(points[chain[-1]], points[idx], tangent, spacing)
                if cost < best_cost:
                    best, best_cost = chain, cost
        if best is None:
            chains.append([idx])
        else:
            best.append(idx)
    return [chain for chain in chains if len(chain) >= 2]


def projection_layer_score(layers):
    if len(layers) < 2:
        return (-1, -1, -1, -1, -np.inf, -np.inf, -np.inf)
    lengths = [len(layer["indices"]) for layer in layers]
    capacity = sum(min(a, b) - 1 for a, b in zip(lengths, lengths[1:]))
    return (sum(lengths), int(np.median(lengths)), int(np.percentile(lengths, 75)), -len(layers),
            capacity, sum(layer["t_span"] for layer in layers), -sum(layer["std_n"] for layer in layers))


def build_layers_by_projection(points, direction=None):
    spacing = _spacing(points)
    pairs = _neighbor_pairs(points) if direction is None else ()
    axes = candidate_tangents_from_pair_vectors(points, pairs) if direction is None else [canonical_axis(direction)]
    best_key, best = None, ([], axes[0])
    for axis in axes:
        tangent = canonical_axis(axis)
        support = direction_support_score(points, pairs, tangent, spacing) if pairs else ()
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
                best_key, best = key, (layers, fixed)
    return best if len(best[0]) >= 2 else ([], axes[0])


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
    families = sorted((_mean_axis(angles[g], weights[g]), i, g) for i, g in enumerate(retained))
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
    return {"labels": labels, "seeds": seeds, "centers": centers, "angles": angles,
            "agreement": agreement, "boundaries": boundaries, "dominant": int(np.argmax(counts))}


def build_atomic_layers(points, domains, settings):
    if domains is None or domains["agreement"] < settings.min_domain_agreement:
        return build_layers_by_projection(points)
    regions = []
    for label, angle in enumerate(domains["centers"]):
        indices = np.flatnonzero(domains["labels"] == label)
        layers, tangent = build_layers_by_projection(points[indices], axis_vector_from_angle_deg(angle))
        if not layers:
            continue
        for layer in layers:
            layer.update(indices=indices[layer["indices"]], direction_class=label, direction_class_angle_deg=float(angle))
        if len(indices) == len(points):
            return layers, tangent
        regions.append((label, layers))
    if len(regions) == 1:
        label, _ = regions[0]
        angle = float(domains["centers"][label])
        layers, tangent = build_layers_by_projection(points, axis_vector_from_angle_deg(angle))
        if layers:
            for layer in layers:
                layer.update(direction_class=label, direction_class_angle_deg=angle)
            return layers, tangent
    elif regions:
        tangent = axis_vector_from_angle_deg(domains["centers"][domains["dominant"]])
        return [layer for _, group in regions for layer in group], tangent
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
        if np.isfinite(_edge_cost(a, b, tangent, spacing)):
            delta = b - a
            distance = np.linalg.norm(delta)
            unit, axis = delta / distance, tangent / np.linalg.norm(tangent)
            angle = np.degrees(np.arctan2(cross2d(axis, unit), axis @ unit))
            scores.append((distance, abs(angle)))
    return min(scores, default=None)


def merge_contiguous_layer_segments(points, layers, tangent, spacing):
    groups = defaultdict(list)
    for layer in layers:
        groups[layer.get("direction_class")].append(layer)
    if len(groups) > 1:
        combined = []
        for _, group in sorted(groups.items()):
            axis = _layer_tangent(group[0])
            combined.extend(merge_contiguous_layer_segments(points, group, axis, spacing))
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
        merged = _segment_from_layer(points, indices, working[i], axis=tangent)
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
                  if not np.isfinite(_edge_cost(points[a], points[b], tangent, spacing))]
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
                        and np.isfinite(_edge_cost(points[a], points[b], tangent, spacing))):
                    options.append((abs(np.log(max(ratio, EPS))), layer_id, left["i"], middle))
        if not options:
            return records
        _, layer_id, _, middle = min(options)
        layer = layers[layer_id]
        retained = layer["indices"][layer["indices"] != middle]
        layers[layer_id] = _segment_from_layer(points, retained, layer)
        layers[layer_id]["layer_id"] = layer_id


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
    if min(lengths) <= EPS or not np.isfinite(lengths).all():
        return None
    if not (np.min(angles) >= 50.0 - EPS and np.max(angles) <= 130.0 + EPS):
        return None
    axis = canonical_axis(axis)
    normal = np.array([-axis[1], axis[0]])
    left_edge, right_edge = xy[3] - xy[0], xy[2] - xy[1]
    left, right = np.linalg.norm(left_edge), np.linalg.norm(right_edge)
    if max(left, right) / spacing > MAX_CROSS_LAYER_DISTANCE:
        return None
    if min(abs(left_edge @ normal), abs(right_edge @ normal)) / spacing < 0.5:
        return None
    step = np.median([_positive_median(np.diff(r["layer"]["t"]), spacing) for r in (top, bottom)] + [spacing])
    shift = bottom["t_mid"] - top["t_mid"]
    sign = int(np.sign(shift)) if abs(shift) > 0.2 * max(step, EPS) else 0
    return {
        "indices": ids, "pts": xy, "quad_vertex_order": LAYER_QUAD_VERTEX_ORDER,
        "layer_a": layer["layer_id"], "layer_b": bottom["layer"]["layer_id"],
        "i": top["i"], "j": bottom["i"], "topology_t_center": 0.5 * (top["t_mid"] + bottom["t_mid"]),
        "area": area, "long_len": max(lengths), "aspect": max(lengths) / (min(lengths) + EPS),
        "rectangle_score": rectangle_score(xy, angles=angles), "direction_class": layer.get("direction_class"),
        "geometric_tilt_sign": sign, "cross_layer_edge_length_sum": float(left + right),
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
    return filter_nonadjacent_layer_quads(points, layers, candidates)


def _cell_conflicts(cells):
    """Index cells that overlap in area or occupy the same side of a layer interval."""
    blocked = [{i} for i in range(len(cells))]
    by_slot = defaultdict(set)
    for i, q in enumerate(cells):
        q["candidate_id"] = i
        for slot in interval_quad_slots(q):
            by_slot[slot].add(i)
    for group in by_slot.values():
        for i in group:
            blocked[i].update(group)
    if not cells:
        return blocked

    polygons = shapely.polygons([q["pts"] for q in cells])
    i, j = shapely.STRtree(polygons).query(polygons)
    lo, hi = np.split(shapely.bounds(polygons), 2, axis=1)
    nearby = (i < j) & (hi[i] > lo[j] + 1e-9).all(axis=1) & (hi[j] > lo[i] + 1e-9).all(axis=1)
    i, j = i[nearby], j[nearby]
    overlap = shapely.area(shapely.intersection(polygons[i], polygons[j]))
    areas = np.array([q["area"] for q in cells])
    threshold = np.maximum(1e-6, 1e-8 * np.minimum(areas[i], areas[j]))
    for a, b in zip(i[overlap > threshold], j[overlap > threshold]):
        blocked[a].add(b)
        blocked[b].add(a)
    return blocked


def _contains_other_atom(quad, points, tree):
    xy = quad["pts"]
    lower, upper = xy.min(axis=0), xy.max(axis=0)
    radius = 0.5 * np.linalg.norm(upper - lower) + 1e-7
    nearby = tree.query_ball_point(0.5 * (lower + upper), radius)
    others = points[[i for i in nearby if i not in quad["indices"]]]
    others = others[((others > lower + 1e-7) & (others < upper - 1e-7)).all(axis=1)]
    edges = np.roll(xy, -1, axis=0) - xy
    offsets = others[:, None, :] - xy
    sides = cross2d(edges, offsets)
    return np.any((sides > 1e-7).all(axis=1) | (sides < -1e-7).all(axis=1))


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
                    sides = cross2d(edges, offsets)
                    tol = 1e-10 * max(np.max(np.sum(edges**2, axis=1)), EPS)
                    if np.any(np.all(sides >= -tol, axis=1) | np.all(sides <= tol, axis=1)):
                        continue
                gaps.append((a, b, c))
    return gaps


def interval_quad_slots(q: Mapping[str, object]) -> tuple[tuple[int, int, str], ...]:
    return ((int(q["layer_a"]), int(q["i"]), "bottom"), (int(q["layer_b"]), int(q["j"]), "top"))


def interval_candidate_priority(q):
    return (q["cross_layer_edge_length_sum"], q["rectangle_score"], q["layer_a"], q["layer_b"],
            q["i"], q["j"], tuple(q["indices"]))


def consecutive_tilt_runs(quads):
    """Find one- or two-cell tilt islands along diagonals of the interval grid."""
    strips = defaultdict(list)
    for q in quads:
        strips[(_quad_pair(q), q["j"] - q["i"])].append(q)
    for (pair, _), cells in sorted(strips.items()):
        run = []
        for q in sorted(cells, key=lambda cell: cell["i"]):
            if run and (q["i"] != run[-1]["i"] + 1 or q["geometric_tilt_sign"] != run[-1]["geometric_tilt_sign"]):
                if len(run) <= 2 and run[0]["geometric_tilt_sign"]:
                    yield pair, run[0]["geometric_tilt_sign"], run
                run = []
            run.append(q)
        if len(run) <= 2 and run[0]["geometric_tilt_sign"]:
            yield pair, run[0]["geometric_tilt_sign"], run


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


def _blocked_ids(cells, conflicts):
    return {i for cell in cells for i in conflicts[cell["candidate_id"]]}


def _best_replacement(block, fixed, candidates, points, spacing, layer_edges, gap_count, conflicts):
    centers = _centers(block)
    center = centers.mean(axis=0)
    nearby = [q for q in fixed if np.linalg.norm(q["pts"].mean(axis=0) - center) <= 4.0 * spacing]
    before = len(triangular_mesh_gaps(nearby + block, points, spacing, layer_edges))
    fixed_edges = {edge for q in fixed for edge in _quad_edges(q)}
    best_score, best = None, None
    for size in (len(block), len(block) + 1):
        for combo in itertools.combinations(candidates, size):
            if any(b["candidate_id"] in conflicts[a["candidate_id"]] for a, b in itertools.combinations(combo, 2)):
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


def reorient_isolated_tilt_blocks(points, selected, candidates, spacing, layer_edges, domains, gaps, conflicts):
    working = list(selected)
    runs = []
    for pair, sign, block in consecutive_tilt_runs(working):
        if island_gap_eligibility(block, gaps, layer_edges, domains):
            x, y = _centers(block).mean(axis=0)
            runs.append(((y, x, *pair), sign, [_quad_key(q) for q in block], block[0]["direction_class"]))
    flips = 0
    current_gaps = gaps
    for _, sign, keys, domain in sorted(runs, key=lambda run: run[0]):
        positions = {_quad_key(q): i for i, q in enumerate(working)}
        if any(key not in positions for key in keys):
            continue
        source_positions = {positions[key] for key in keys}
        source = [working[i] for i in sorted(source_positions)]
        if not island_gap_eligibility(source, current_gaps, layer_edges, domains):
            continue
        opposite = [q for q in candidates if q["geometric_tilt_sign"] == -sign
                    and (domain is None or q["direction_class"] in (None, domain))]
        radius = 2.5 * spacing
        options = _nearby_replacements(source, opposite, radius)
        involved = source_positions | _support_positions(working, source_positions, options, -sign)
        block = [working[i] for i in sorted(involved)]
        fixed = [q for i, q in enumerate(working) if i not in involved]
        blocked = _blocked_ids(fixed, conflicts)
        local = [q for q in _nearby_replacements(block, opposite, radius) if q["candidate_id"] not in blocked][:16]
        replacement = _best_replacement(block, fixed, local, points, spacing, layer_edges, len(current_gaps), conflicts)
        if replacement is not None:
            working = fixed + replacement
            current_gaps = triangular_mesh_gaps(working, points, spacing, layer_edges)
            flips += 1
    return sorted(working, key=_quad_order), current_gaps, flips


def select_interval_quads(points, layers, candidates, spacing):
    tree = cKDTree(points)
    # Chains partition the atoms. Each unordered interval pair produces at most one cell.
    permitted = [q for q in candidates if not _contains_other_atom(q, points, tree)]
    ranked = sorted(permitted, key=interval_candidate_priority)
    conflicts = _cell_conflicts(permitted)
    layer_edges = [(a, b) for layer in layers for a, b in itertools.pairwise(layer["indices"])]
    indices = defaultdict(list)
    for q in permitted:
        indices[_quad_pair(q)].append((q["i"], q["j"]))
    domains = {}
    for pair, slots in indices.items():
        i, j = zip(*slots)
        domains[pair] = (min(i), max(i), min(j), max(j))

    def fill(working, gaps=None):
        blocked = _blocked_ids(working, conflicts)
        for q in ranked:
            if q["candidate_id"] in blocked:
                continue
            if gaps is not None:
                remaining = triangular_mesh_gaps(working + [q], points, spacing, layer_edges)
                if len(remaining) > len(gaps):
                    continue
                gaps = remaining
            working.append(q)
            blocked.update(conflicts[q["candidate_id"]])
        return gaps

    working = []
    fill(working)
    gaps = triangular_mesh_gaps(working, points, spacing, layer_edges)
    initial_gaps, initial_size = len(gaps), len(working)
    while gaps:
        working, gaps, flips = reorient_isolated_tilt_blocks(
            points, working, permitted, spacing, layer_edges, domains, gaps, conflicts)
        if not flips:
            break
        gaps = fill(working, gaps)
    return working, {"num_triangular_gaps_before_reorientation": initial_gaps,
                     "num_triangular_gaps_after_reorientation": len(gaps),
                     "num_quads_added_by_reorientation": len(working) - initial_size}


def build_consistent_tilt_quads(points, domains, settings):
    if len(points) < 4:
        return [], [], {"message": "not_enough_points"}
    spacing = _spacing(points)
    layers, tangent = build_atomic_layers(points, domains, settings)
    layers = merge_contiguous_layer_segments(points, layers, tangent, spacing)
    layers = enforce_final_layer_continuity(points, layers, spacing)
    if len(layers) < 2:
        return [], layers, {"message": "not_enough_layers"}
    records = prune_short_intervals(points, layers, spacing, settings.min_local_intervals)
    candidates = collect_nearby_interval_quads(points, layers, records, spacing)
    quads, repair = select_interval_quads(points, layers, candidates, spacing)
    # Keep the published ordering for cells tied at the same layer-pair midpoint.
    quads.sort(key=lambda q: (*_quad_order(q), q["rectangle_score"], q["aspect"], q["long_len"], q["area"]))
    for i, q in enumerate(quads):
        q["quad_id"] = i
    by_class = defaultdict(list)
    for layer in layers:
        by_class[layer.get("direction_class", 0)].append(layer)
    rows = [{"direction_class": label, "num_layers": len(group),
             "angle_deg": group[0].get("direction_class_angle_deg", axis_angle_from_vector_deg(tangent))}
            for label, group in sorted(by_class.items())]
    meta = {"message": "ok", "num_points": len(points), "num_layers": len(layers), "num_quads": len(quads),
            "num_direction_classes": len(rows), "direction_class_rows": rows, **repair}
    return quads, layers, meta


@dataclass
class QuadMeshResult:
    source_file: str
    points: pd.DataFrame
    raw_quads: list[dict] = field(repr=False)
    raw_layers: list[dict] = field(repr=False)
    meta: dict
    orientation: dict | None = field(repr=False)

    @cached_property
    def points_xy(self):
        return self.points[["x", "y"]].to_numpy(dtype=float)

    @cached_property
    def quads(self):
        return pd.DataFrame([{"quad_id": q["quad_id"],
                              **{f"point_id_{i}": idx for i, idx in enumerate(q["indices"], 1)},
                              **{f"x{i}": value for i, value in enumerate(q["pts"].flat, 1)}}
                             for q in self.raw_quads])

    @cached_property
    def layers(self):
        return pd.DataFrame([{"layer_id": layer["layer_id"], "point_indices": ";".join(map(str, layer["indices"])),
                              "direction_class": layer.get("direction_class", np.nan),
                              "single_layer_direction_x": layer["single_layer_direction_x"],
                              "single_layer_direction_y": layer["single_layer_direction_y"]} for layer in self.raw_layers])

    @property
    def num_points(self):
        return len(self.points)

    @property
    def num_layers(self):
        return len(self.raw_layers)

    @property
    def num_quads(self):
        return len(self.raw_quads)


def build_mesh_from_file(file_path: str | Path | TextIO, *, require_quads=True, settings=MeshSettings()) -> QuadMeshResult:
    """Build a mesh from y,x coordinates in a CSV or a delimited text file."""
    source = load_atom_coordinates_from_txt(file_path)
    points = filter_points_with_dbscan(source)
    xy = points[["x", "y"]].to_numpy(dtype=float)
    domains = classify_points_by_nearest_neighbor_axis(xy, settings.orientation_tolerance_deg)
    quads, layers, meta = build_consistent_tilt_quads(xy, domains, settings)
    meta.update(dbscan_original_num_points=len(source), dbscan_removed_num_points=len(source) - len(points))
    if require_quads and not quads:
        raise RuntimeError(f"No topology quads generated. Meta: {meta}")
    ids = np.array([q["indices"] for q in quads], dtype=int).ravel()
    points["quad_count"] = np.bincount(ids, minlength=len(points))
    first = np.full(len(points), len(quads))
    np.minimum.at(first, ids, np.repeat(np.arange(len(quads)), 4))
    points["first_quad_id"] = np.where(first < len(quads), first, np.nan)
    name = str(file_path) if isinstance(file_path, (str, Path)) else getattr(file_path, "name", "<coordinates>")
    return QuadMeshResult(name, points, quads, layers, meta, domains)


__all__ = ["MeshSettings", "QuadMeshResult", "build_mesh_from_file"]
