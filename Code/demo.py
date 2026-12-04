"""Segment quadrilateral cells using AtomSegNet positions in image pixels."""
from argparse import ArgumentParser
from pathlib import Path

from predict_coordinates import load_model, predict_mesh

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / 'examples'


def run(coordinates, model_path, output):
    mesh, features, quads, phases = predict_mesh(coordinates, load_model(model_path))
    source_rows = mesh.points.set_index('point_id').source_row
    result = features[['quad_id']].copy()
    for i, letter in enumerate('abcd'):
        result[f'point_{letter}'] = source_rows.loc[[q['indices'][i] for q in quads]].to_numpy()
    result[['f1', 'f2']] = features[['f1', 'f2']]
    result['pred_phase'] = phases.pred_phase
    output.mkdir(parents=True, exist_ok=True)
    result.to_csv(output / 'mesh_phases.csv', index=False)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--coordinates', type=Path, default=EXAMPLE / 'figure2_coordinates.csv', help='atomic-column coordinates in y,x pixel order')
    parser.add_argument('--model', type=Path, default=ROOT / 'model/gda.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'build/example')
    args = parser.parse_args()
    run(args.coordinates, args.model, args.output)
