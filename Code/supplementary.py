"""Recompute SI descriptor, covariance, orientation and coordinate-transform comparisons."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score
from sklearn.preprocessing import MinMaxScaler

from atom_quad_mesh import build_mesh_from_file, classify_points_by_nearest_neighbor_axis
from modeling import FEATURE_COLUMNS, LABEL_ORDER, make_models
from predict_coordinates import load_model, predict_mesh

ROOT = Path(__file__).resolve().parents[1]


class GaussianComparison:
    """GDA fit for descriptor subsets and covariance comparisons."""

    def __init__(self, covariance='full'):
        self.covariance = covariance

    def fit(self, x, y):
        self.scaler = MinMaxScaler().fit(x)
        scaled = self.scaler.transform(x)
        grouped = [scaled[y == label] for label in LABEL_ORDER]
        self.means = np.array([group.mean(axis=0) for group in grouped])
        centered = [group - mean for group, mean in zip(grouped, self.means)]
        covariances = [group.T @ group / len(group) for group in centered]
        if self.covariance == 'shared':
            pooled = sum(cov * len(group) for cov, group in zip(covariances, grouped)) / len(y)
            covariances = [pooled] * len(grouped)
        elif self.covariance == 'diag':
            covariances = [np.diag(np.diag(cov)) for cov in covariances]
        self.covariances = np.array(covariances) + np.eye(x.shape[1]) * 1e-6
        return self

    def predict(self, x):
        scaled = self.scaler.transform(x)
        scores = []
        for mean, covariance in zip(self.means, self.covariances):
            delta = scaled - mean
            distance = np.einsum('ij,ij->i', delta, np.linalg.solve(covariance, delta.T).T)
            scores.append(-0.5 * (distance + np.linalg.slogdet(covariance)[1]))
        return np.asarray(LABEL_ORDER)[np.argmax(scores, axis=0)]


def classify_subsets(training, test, output):
    models = make_models(gaussian_tail_threshold=0)
    x, y = training[FEATURE_COLUMNS].to_numpy(), training.label.to_numpy()
    test_x = test[FEATURE_COLUMNS].to_numpy()
    labels = test.label
    settings = []
    for key, title in [('gmm', 'GDA classifier'), ('logistic_regression', 'Logistic regression'), ('kmeans', 'K-means')]:
        for columns in [(0,), (1,), (0, 1)]:
            model = GaussianComparison() if key == 'gmm' else clone(models[key])
            settings.append((title, columns, model))
    for cov in ('full', 'diag', 'shared'):
        settings.append((f'GDA ({cov})', (0, 1), GaussianComparison(cov)))
    rows = []
    predictions = pd.DataFrame({'test_cell_id': test.cell_id, 'label': labels})
    for name, columns, model in settings:
        descriptor = '+'.join(FEATURE_COLUMNS[i] for i in columns)
        prediction = model.fit(x[:, columns], y).predict(test_x[:, columns])
        rows.append({'classifier': name, 'features': descriptor,
                     'macro_f1': f1_score(labels, prediction, average='macro')})
        predictions[f'{name} {descriptor}'] = prediction
    scores = pd.DataFrame(rows)
    reference = pd.read_csv(ROOT / 'data/benchmark/reference_ablation.csv')
    pd.testing.assert_frame_equal(scores, reference, atol=1e-12, rtol=1e-10)
    scores.to_csv(output / 'ablation_scores.csv', index=False)
    predictions.to_csv(output / 'ablation_predictions.csv', index=False)


def orientation_mesh(source, output):
    mesh = build_mesh_from_file(source, min_layer_atoms=2, use_multi_orientation=True)
    points = mesh.points[['x', 'y']].to_numpy()
    domains = classify_points_by_nearest_neighbor_axis(points)
    corners = mesh.quads[[f'point_id_{i}' for i in range(1, 5)]].to_numpy()
    labels = domains['labels'][corners]
    if (labels != labels[:, :1]).any():
        raise ValueError('Mesh cell spans orientation domains.')
    mesh.points.assign(seed=domains['orientation_seed_labels'], domain=domains['labels']).to_csv(
        output / 'orientation_points.csv', index=False)
    mesh.layers.to_csv(output / 'orientation_layers.csv', index=False)
    mesh.quads.assign(domain=labels[:, 0]).to_csv(output / 'orientation_cells.csv', index=False)
    print(f'{len(points)} retained columns, {len(mesh.layers)} layers, {len(mesh.quads)} cells')


def transformed_meshes(source, output):
    coords = pd.read_csv(source, float_precision='round_trip')
    xy = coords[['x', 'y']].to_numpy()
    center = xy.mean(axis=0)
    transforms = {'original': np.eye(2)}
    for angle in (30, 60, 90, 180, 270):
        cosine, sine = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
        transforms[f'rotation_{angle}'] = np.array([[cosine, -sine], [sine, cosine]])
    transforms.update(horizontal_flip=np.diag([-1, 1]), vertical_flip=np.diag([1, -1]))
    model = load_model(ROOT / 'model/gda.json')
    results = []
    with TemporaryDirectory() as tmp:
        source = Path(tmp) / 'coordinates.txt'
        for name, transform in transforms.items():
            transformed = (xy - center) @ transform.T + center
            np.savetxt(source, transformed[:, ::-1], fmt='%.12f')
            mesh, features, quads, phases = predict_mesh(source, model)
            rows = mesh.points.set_index('point_id').source_row
            keys = [tuple(sorted(rows.loc[q['indices']].tolist())) for q in quads]
            cell_phases = dict(zip(keys, phases.pred_phase))
            if name == 'original':
                original = cell_phases
            shared = original.keys() & cell_phases.keys()
            results.append({'variant': name, 'units': len(features), 'same_vertices': len(shared),
                            'same_phase': sum(original[key] == cell_phases[key] for key in shared)})
    pd.DataFrame(results).to_csv(output / 'transform_comparison.csv', index=False)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'build/supplementary')
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(ROOT / 'data/benchmark/train.csv')
    classify_subsets(train.loc[train.retained_for_training], pd.read_csv(ROOT / 'data/benchmark/test.csv'), output)
    orientation_mesh(ROOT / 'data/mesh/orientation_coordinates.csv', output)
    transformed_meshes(ROOT / 'data/mesh/transform_coordinates.csv', output)
