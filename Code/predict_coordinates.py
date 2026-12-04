"""Build descriptors and phase predictions for a quadrilateral lattice mesh."""
from pathlib import Path

import json
import numpy as np
import pandas as pd

from atom_quad_mesh import build_mesh_from_file
from geometry_features import LAYER_QUAD_VERTEX_ORDER, PHASE_FEATURE_SCHEMA, FEATURE_PROTOCOL, quad_row
from modeling import FEATURE_COLUMNS, LABEL_NAMES, LABEL_ORDER


def load_model(model_path):
    parameters = json.loads(Path(model_path).read_text())
    if parameters['feature_protocol'] != FEATURE_PROTOCOL or parameters['features'] != FEATURE_COLUMNS:
        raise ValueError('The model parameters use a different geometric descriptor protocol.')
    if parameters['labels'] != LABEL_ORDER:
        raise ValueError('The model must define RS, O1, and O3 in that order.')
    if parameters.get('algorithm', 'gda') not in ('gda', 'kmeans', 'logistic_regression'):
        raise ValueError('The model must use GDA, K-means, or logistic regression.')
    return parameters


def predict_gda(x, model):
    scores = []
    for mean, covariance, prior in zip(model['means'], model['covariances'], model['priors']):
        factor = np.linalg.cholesky(np.asarray(covariance))
        delta = np.linalg.solve(factor, (x - mean).T)
        distance = np.sum(delta**2, axis=0)
        log_determinant = 2 * np.log(np.diagonal(factor)).sum()
        scores.append(np.log(prior) - .5 * (distance + log_determinant))
    return np.asarray(model['labels'])[np.argmax(scores, axis=0)]


def predict_features(features, model):
    x = features[FEATURE_COLUMNS].to_numpy(dtype=float)
    x = x * np.asarray(model['scaler']['scale']) + np.asarray(model['scaler']['offset'])
    algorithm = model.get('algorithm', 'gda')
    if algorithm == 'gda':
        labels = predict_gda(x, model)
    elif algorithm == 'kmeans':
        offsets = x[:, None, :] - np.asarray(model['centers'])
        centers = np.argmin(np.sum(offsets**2, axis=2), axis=1)
        labels = np.asarray(model['cluster_labels'])[centers]
    elif algorithm == 'logistic_regression':
        scores = x @ np.asarray(model['coefficients']).T + np.asarray(model['intercepts'])
        labels = np.asarray(model['labels'])[np.argmax(scores, axis=1)]
    else:
        raise ValueError(f'Unsupported model algorithm {algorithm!r}.')
    return pd.DataFrame({'pred_label': labels, 'pred_phase': [LABEL_NAMES[label] for label in labels]},
                        index=features.index)


def build_feature_table(mesh_result) -> tuple[pd.DataFrame, list[dict]]:
    rows = []
    quads = []
    for raw_idx, quad in enumerate(mesh_result.raw_quads):
        pts = np.asarray(quad["pts"], dtype=float)
        if quad.get("quad_vertex_order") != LAYER_QUAD_VERTEX_ORDER:
            raise ValueError("Mesh quadrilateral does not declare the required layer vertex order.")
        row = {
            "source_file": Path(mesh_result.source_file).name,
            "quad_id": int(quad.get("quad_id", raw_idx)),
            "point_indices": ";".join(str(int(idx)) for idx in quad.get("indices", [])),
            "layer_a": quad.get("layer_a", np.nan),
            "layer_b": quad.get("layer_b", np.nan),
            "topology_t_center": quad.get("topology_t_center", np.nan),
        }

        row.update(quad_row(pts))
        row["feature_schema"] = PHASE_FEATURE_SCHEMA
        if np.all(np.isfinite([row[name] for name in FEATURE_COLUMNS])):
            rows.append(row)
            quads.append(quad)
    return pd.DataFrame(rows), quads


def predict_mesh(coordinates, model):
    mesh = build_mesh_from_file(coordinates, min_layer_atoms=2, use_multi_orientation=True)
    features, geometry = build_feature_table(mesh)
    if features.empty:
        raise ValueError('The mesh has no cells with finite geometric descriptors.')
    return mesh, features, geometry, predict_features(features, model)
