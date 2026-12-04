# STEM phase segmentation in lithium-ion battery cathodes

Gaussian discriminant analysis (GDA), logistic regression and K-means classify each quadrilateral mesh cell as RS, O1 or O3 from two dimensionless descriptors, `f1` and `f2`.

## Figure 2

| File in `examples/` | Contents |
| --- | --- |
| `figure2_original.dm4` | Original 2048 × 2048 STEM acquisition |
| `figure2_stem.png` | 400 × 400 field used in Figure 2a |
| `figure2_super_resolution.png` | AtomSegNet super-resolution image used in Figure 2b |
| `figure2_atomsegnet_points.png` | AtomSegNet detections overlaid on the STEM field |
| `figure2_coordinates.csv` | Positions of the 384 atomic columns, in zero-based `y,x` pixels of the 400 × 400 field |
| `figure2_features.csv` | Four vertex IDs, `f1`, `f2` and the predicted phase for each of the 306 cells |

Vertex IDs in columns `point_a` through `point_d` refer to zero-based data rows in the coordinate CSV.

## Run

Use Python 3.11. The fitted classifiers are in `model/`, the training and evaluation CSVs in `data/benchmark/`, and the Figure 4 coordinates and strain results in `data/strain/`. In the benchmark CSVs, phase labels are 0 (RS), 1 (O1) and 3 (O3).

```sh
python -m pip install -r requirements.txt
python Code/demo.py --output build/figure2
python Code/benchmark.py --output build/benchmark
python Code/reproduce_strain.py --output build/strain
python Code/supplementary.py --output build/supplementary
```

For a different field, pass `--image` and `--coordinates` to the demo. Use `--model model/logistic_regression.json` or `--model model/kmeans.json` to select a comparison model.
