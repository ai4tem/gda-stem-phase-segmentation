"""Reproduce the GDA, logistic regression, and K-means benchmarks and export fitted models."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold

from geometry_features import FEATURE_PROTOCOL
from modeling import FEATURE_COLUMNS, LABEL_ORDER, balanced_sample, make_models
from predict_coordinates import load_model, predict_features

ROOT = Path(__file__).resolve().parents[1]


def parameter_bundle(name, model):
    scaler = model.named_steps['scaler'] if name == 'logistic_regression' else model.scaler_
    bundle = {
        'algorithm': name,
        'feature_protocol': FEATURE_PROTOCOL,
        'features': FEATURE_COLUMNS,
        'labels': LABEL_ORDER,
        'scaler': {'scale': scaler.scale_.tolist(), 'offset': scaler.min_.tolist()},
    }
    if name == 'gda':
        bundle['means'] = [model.models_[label].means_[0].tolist() for label in LABEL_ORDER]
        bundle['covariances'] = [model.models_[label].covariances_[0].tolist() for label in LABEL_ORDER]
        bundle['priors'] = [model.class_priors_[label] for label in LABEL_ORDER]
    elif name == 'kmeans':
        bundle['centers'] = model.model_.cluster_centers_.tolist()
        bundle['cluster_labels'] = [model.cluster_to_label_[i] for i in range(len(LABEL_ORDER))]
    else:
        classifier = model.named_steps['classifier']
        bundle['coefficients'] = classifier.coef_.tolist()
        bundle['intercepts'] = classifier.intercept_.tolist()
    return bundle


def scores(truth, predictions):
    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, predictions, labels=LABEL_ORDER, average='macro', zero_division=0,
    )
    return {'accuracy': accuracy_score(truth, predictions), 'macro_precision': precision,
            'macro_recall': recall, 'macro_f1': f1}


def run(data, output):
    training = pd.read_csv(data / 'train.csv')
    held_out = pd.read_csv(data / 'test.csv')
    cross_state = pd.read_csv(data / 'cross_state.csv')
    cross_state = cross_state.loc[cross_state.included_in_metrics].copy()

    screen = make_models()['gmm'].fit(training[FEATURE_COLUMNS], training.label)
    retained = screen.training_retained_mask_
    np.testing.assert_array_equal(retained, training.retained_for_training)
    training = training.loc[retained].reset_index(drop=True)
    balanced = balanced_sample(training)
    features = balanced[FEATURE_COLUMNS]
    labels = balanced.label
    split = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(features, labels))

    output.mkdir(parents=True, exist_ok=True)
    model_dir = output / 'models'
    model_dir.mkdir(exist_ok=True)
    metrics, fold_metrics = [], []
    evaluations = {'held_out': held_out, 'cross_state': cross_state}
    predictions = {name: frame.drop(columns=FEATURE_COLUMNS).copy() for name, frame in evaluations.items()}

    for key, model in make_models(gaussian_tail_threshold=0).items():
        name = 'gda' if key == 'gmm' else key
        fold_scores = []
        for fold, (fit_rows, validation_rows) in enumerate(split, start=1):
            fitted = clone(model).fit(features.iloc[fit_rows], labels.iloc[fit_rows])
            predicted = fitted.predict(features.iloc[validation_rows])
            result = scores(labels.iloc[validation_rows], predicted)
            fold_scores.append(result)
            fold_metrics.append({'model': name, 'fold': fold, 'n': len(validation_rows), **result})
        metrics.append({'model': name, 'dataset': 'cross_validation', 'n': len(balanced),
                        **pd.DataFrame(fold_scores).mean().to_dict()})

        model.fit(training[FEATURE_COLUMNS], training.label)
        model_path = model_dir / f'{name}.json'
        model_path.write_text(json.dumps(parameter_bundle(name, model), indent=2) + '\n', encoding='utf-8')
        portable = load_model(model_path)
        for dataset, frame in evaluations.items():
            predicted = model.predict(frame[FEATURE_COLUMNS])
            np.testing.assert_array_equal(predicted, predict_features(frame, portable).pred_label)
            predictions[dataset][f'pred_{name}'] = predicted
            metrics.append({'model': name, 'dataset': dataset, 'n': len(frame),
                            **scores(frame.label, predicted)})

    actual = pd.DataFrame(metrics)
    published = pd.read_csv(data / 'reference_scores.csv')
    keys = ['model', 'dataset', 'n']
    actual_f1 = actual.set_index(keys).macro_f1.sort_index()
    reference_f1 = published.set_index(keys).macro_f1.sort_index()
    pd.testing.assert_series_equal(actual_f1, reference_f1, rtol=1e-10, atol=1e-12)
    actual.to_csv(output / 'metrics.csv', index=False)
    pd.DataFrame(fold_metrics).to_csv(output / 'cross_validation_folds.csv', index=False)
    for name, frame in predictions.items():
        frame.to_csv(output / f'{name}_predictions.csv', index=False)
    print(f'Retained {len(training)} training cells from {len(retained)}. Verified all reference macro-F1 scores.')
    print(actual.to_string(index=False))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'build/benchmark')
    options = parser.parse_args()
    run(ROOT / 'data/benchmark', options.output)
