"""Rebuild the published full-field and local strain measurements from atom coordinates."""

from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from predict_coordinates import load_model, predict_mesh
from strain_analysis import METRICS, compute_strains, measure_basis, requested_angular_index

ROOT = Path(__file__).resolve().parents[1]
LOCAL_REGIONS = {'mixed_phase': 'Region I', 'o3_interior': 'Region II'}
VERTICES = [f'x{i}' for i in range(1, 9)]


def strain_against_reference(polygons, phases, reference):
    basis = measure_basis(polygons)
    matched = reference.loc[phases]
    mirrored = (phases == 'O3') & (basis['b_parallel'] * matched.canonical_tilt_sign.to_numpy() < 0)
    return {
        'angular_index': requested_angular_index(basis['theta_raw'], matched.theta0_rad, mirrored),
        'normal_parallel': basis['length'] / matched.parallel_length_reference_px.to_numpy() - 1,
        'normal_perpendicular': basis['height'] / matched.height_reference_px.to_numpy() - 1,
    }


def o3_comparison(cells):
    rows = []
    for region, group in LOCAL_REGIONS.items():
        selected = cells.loc[(cells.region == region) & (cells.reference_phase == 'O3')]
        for metric in METRICS:
            signed = 100 * selected[metric].to_numpy()
            absolute = np.abs(signed)
            q25, q75 = np.quantile(absolute, [0.25, 0.75])
            rows.append({'group': group, 'metric': metric, 'n_motifs': len(signed),
                         'signed_mean_percent': signed.mean(), 'signed_median_percent': np.median(signed),
                         'median_absolute_percent': np.median(absolute), 'mean_absolute_percent': absolute.mean(),
                         'q25_absolute_percent': q25, 'q75_absolute_percent': q75})
    return pd.DataFrame(rows)


def compare_numeric(actual, expected, keys):
    actual = actual.set_index(keys).sort_index()
    expected = expected.set_index(keys).sort_index()
    pd.testing.assert_frame_equal(actual[expected.columns], expected, check_dtype=False, rtol=1e-9, atol=1e-10)


def run(data, output):
    coordinates = pd.read_csv(data / 'coordinates.csv')
    model = load_model(ROOT / 'model/gda.json')
    tables = []
    with TemporaryDirectory(prefix='gda-strain-') as directory:
        for region in ('full_field', *LOCAL_REGIONS):
            source = Path(directory) / f'{region}.csv'
            coordinates.loc[coordinates.region == region, ['y', 'x']].to_csv(source, index=False)
            _, features, _, predictions = predict_mesh(source, model)
            cells = features.join(predictions)
            cells = cells.loc[cells.pred_phase.isin(['O1', 'O3'])].copy()
            polygons = cells[VERTICES].to_numpy().reshape(-1, 4, 2)
            phases = cells.pred_phase.to_numpy()
            ids = cells.quad_id.astype(str)
            if region == 'full_field':
                strain, references = compute_strains(polygons, phases)
                lattice = pd.DataFrame(references).set_index('reference_phase')
            else:
                ids = region + ':' + ids
                strain = strain_against_reference(polygons, phases, lattice)
            centroids = polygons.mean(axis=1)
            tables.append(pd.DataFrame({'region': region, 'quad_id': ids.to_numpy(), 'reference_phase': phases,
                                        'centroid_x_px': centroids[:, 0], 'centroid_y_px': centroids[:, 1],
                                        **{metric: strain[metric] for metric in METRICS}}))

    cells = pd.concat(tables, ignore_index=True)
    expected_cells = pd.read_csv(data / 'reference_cells.csv', dtype={'quad_id': str})
    compare_numeric(cells, expected_cells, ['region', 'quad_id'])
    lattice = lattice.reset_index()
    compare_numeric(lattice, pd.read_csv(data / 'reference_lattice.csv'), ['reference_phase'])

    expected_profiles = pd.read_csv(data / 'reference_profiles.csv', dtype={'quad_id': str})
    keys = ['region', 'quad_id']
    profiles = expected_profiles.drop(columns=list(METRICS)).merge(
        cells[[*keys, *METRICS]], on=keys, how='left', validate='many_to_one',
    )
    compare_numeric(profiles, expected_profiles, ['region', 'path_order'])
    comparison = o3_comparison(cells)
    compare_numeric(comparison, pd.read_csv(data / 'reference_o3_comparison.csv'), ['group', 'metric'])

    output.mkdir(parents=True, exist_ok=True)
    cells.to_csv(output / 'cell_strain.csv', index=False)
    lattice.to_csv(output / 'phase_references.csv', index=False)
    profiles.to_csv(output / 'strain_profiles.csv', index=False)
    comparison.to_csv(output / 'o3_comparison.csv', index=False)
    print('Verified strain results for ' + ', '.join(f'{len(x)} {r} cells' for r, x in cells.groupby('region')))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'build/strain')
    options = parser.parse_args()
    run(ROOT / 'data/strain', options.output)
