"""Segment quadrilateral cells using AtomSegNet positions in image pixels."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from PIL import Image

from predict_coordinates import load_model, predict_mesh

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / 'examples'


def run(image_path, coordinates, model_path, output):
    if coordinates is None:
        if image_path.resolve() != (EXAMPLE / 'figure2_stem.png').resolve():
            raise ValueError('Supply --coordinates for this image.')
        coordinates = EXAMPLE / 'figure2_coordinates.csv'
    with Image.open(image_path) as image:
        size = np.asarray(image.size)
        image.verify()
    mesh, features, quads, phases = predict_mesh(coordinates, load_model(model_path))
    xy = mesh.points[['x', 'y']].to_numpy()
    if np.any(xy < 0) or np.any(xy >= size):
        raise ValueError('Atom positions fall outside the image.')
    source_rows = mesh.points.set_index('point_id').source_row
    result = features[['quad_id']].copy()
    for i, letter in enumerate('abcd'):
        result[f'point_{letter}'] = source_rows.loc[[q['indices'][i] for q in quads]].to_numpy()
    result[['f1', 'f2']] = features[['f1', 'f2']]
    result['pred_phase'] = phases.pred_phase
    output.mkdir(parents=True, exist_ok=True)
    result.to_csv(output / 'mesh_phases.csv', index=False)
    print(f'{len(mesh.points)} atomic columns, {len(result)} mesh cells')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--image', type=Path, default=EXAMPLE / 'figure2_stem.png')
    parser.add_argument('--coordinates', type=Path, help='atomic-column coordinates in y,x pixel order')
    parser.add_argument('--model', type=Path, default=ROOT / 'model/gda.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'build/figure2')
    args = parser.parse_args()
    run(args.image, args.coordinates, args.model, args.output)
