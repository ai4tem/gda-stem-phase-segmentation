"""Run geometry-informed phase classification and cellwise strain on one STEM example."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
import json

import numpy as np
import pandas as pd
from PIL import Image

from predict_coordinates import load_model, predict_mesh
from strain_analysis import METRICS, compute_strains

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_IMAGE = ROOT / 'examples/figure2_stem.png'
EXAMPLE_COORDINATES = ROOT / 'examples/figure2_coordinates.csv'


def run(image_path, coordinates, model_path, output):
    with Image.open(image_path) as image:
        raster_size = np.asarray(image.size)
        embedded = image.info.get('atomic_columns_yx')
        image.verify()
    if coordinates is None and image_path.resolve() == EXAMPLE_IMAGE.resolve():
        coordinates = EXAMPLE_COORDINATES
    if coordinates is None and not embedded:
        raise ValueError('Provide registered y,x pixel coordinates using --coordinates.')
    model = load_model(model_path)
    with TemporaryDirectory(prefix='stem-demo-') as temporary:
        if coordinates is None:
            coordinates = Path(temporary) / f'{image_path.stem}.csv'
            coordinates.write_text(embedded, encoding='utf-8')
        mesh, features, geometry, phases = predict_mesh(coordinates, model)
    xy = mesh.points[['x', 'y']].to_numpy(dtype=float)
    if np.any(xy < 0) or np.any(xy >= raster_size):
        raise ValueError('Retained coordinates fall outside the STEM image.')
    output.mkdir(parents=True, exist_ok=True)
    pd.concat([features.drop(columns='source_file'), phases], axis=1).to_csv(
        output / 'mesh_phases.csv', index=False)
    eligible = phases.pred_phase.isin(('O1', 'O3')).to_numpy()
    mesh_strain = features.loc[eligible, ['quad_id']].join(phases[['pred_phase']])
    if eligible.any():
        polygons = np.array([row['pts'] for row in geometry])[eligible]
        values, _ = compute_strains(polygons, mesh_strain.pred_phase.to_numpy())
        for component in METRICS:
            mesh_strain[f'{component}_percent'] = 100 * values[component]
    else:
        for component in METRICS:
            mesh_strain[f'{component}_percent'] = pd.Series(dtype=float)
    mesh_strain.to_csv(output / 'mesh_strains.csv', index=False)
    info = {'atomic_columns': len(mesh.points), 'classified_cells': len(features),
            'phase_counts': phases.pred_phase.value_counts().sort_index().to_dict(),
            'cells_with_strain': len(mesh_strain)}
    (output / 'summary.json').write_text(json.dumps(info, indent=2) + '\n')
    print(json.dumps(info, indent=2))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--image', type=Path, default=EXAMPLE_IMAGE)
    parser.add_argument('--coordinates', type=Path, help='registered zero-based pixel coordinates in y,x order')
    parser.add_argument('--model', type=Path, default=ROOT / 'model/gda.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'build')
    args = parser.parse_args()
    run(args.image, args.coordinates, args.model, args.output)
