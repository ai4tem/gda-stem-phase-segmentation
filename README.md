# Crystallography-informed STEM phase segmentation

This repository contains the Python implementation, fitted models, and numerical data for mesh-based phase segmentation and local strain analysis of lithium-ion battery cathodes. Quadrilateral mesh cells are described by two geometric features, `f1` and `f2`, and labeled as rock-salt (RS), O1, or O3.

## Installation

Use Python 3.11 with the versions in `requirements.txt`.

```sh
python -m pip install -r requirements.txt
```

## Segment the Figure 2a field

`examples/figure2_stem.png` is the STEM image used in Figure 2a. The companion CSV contains registered atomic-column positions in zero-based `y,x` pixel order.

```sh
python Code/demo.py --output build/figure2
python Code/demo.py --model model/kmeans.json --output build/figure2_kmeans
python Code/demo.py --model model/logistic_regression.json --output build/figure2_logistic
```

With the default GDA model, the example produces 306 labeled mesh cells from 384 atomic columns. The phase counts are 112 RS, 32 O1, and 162 O3. Phase labels and strain values are written to CSV. To segment a different field, pass its image with `--image` and registered coordinates with `--coordinates`.

## Reproduce the classification benchmarks

```sh
python Code/benchmark.py --output build/benchmark
```

The script screens the original 354 training cells and keeps 346. It uses a class-balanced subset of 276 cells for fivefold evaluation and refits all three models on the retained training set. It reports scores for the 295 fixed test cells and pooled scores for 1,212 valid cells from seven regions spanning different cathodes and electrochemical states. The 11 excluded evaluation cells remain in `data/benchmark/cross_state.csv` with the inclusion flag set to false.

`data/benchmark/train.csv`, `test.csv`, and `cross_state.csv` contain the derived descriptors and reference phase labels. The label codes are `0` for RS, `1` for O1, and `3` for O3. Image and region IDs identify groups within the corresponding table. The same data order, screening and fold seed are used by `Code/benchmark.py`. Recomputed macro-F1 values are checked against `reference_scores.csv`.

The fitted parameter files are `model/gda.json`, `model/kmeans.json`, and `model/logistic_regression.json`. Each includes feature-scaling parameters. GDA stores class means, covariances and priors. K-means stores cluster centers and their matched phase labels. Logistic regression stores coefficients and intercepts. `Code/modeling.py` also exposes the fitting implementations for user-supplied descriptors and labels.

## Reproduce the strain measurements

```sh
python Code/reproduce_strain.py --output build/strain
```

The script starts from the cleaned coordinates used in the manuscript and Supporting Information. The Figure 4 full field contains 643 atomic columns after 11 spurious detections were manually excluded. The script rebuilds the full field and two local meshes, calculates the phase-specific reference configurations from the full field, and applies those references to both local regions. It checks the reproduced per-cell strain values, line profiles, and O3 comparison statistics against the CSV reference tables.

`data/strain/coordinates.csv` identifies the full field and the two local coordinate sets. `reference_profiles.csv` gives the selected mesh cells and their positions along the line profiles. The fractional strain columns `angular_index`, `normal_parallel`, and `normal_perpendicular` correspond to the shear, layer-parallel normal, and layer-normal strain measures. The O3 comparison statistics are expressed in percent.
