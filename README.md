# Atomic-Scale Phase Segmentation and Strain Mapping Data for Layered Oxide Cathodes

Gaussian discriminant analysis (GDA), logistic regression and K-means classify each quadrilateral mesh cell as RS, O1 or O3 from two dimensionless descriptors, `f1` and `f2`.

See the [data record](data/) for the contents of the dataset.

## Run

Use Python 3.11. The fitted classifiers are in `model/`. The [benchmark data](data/benchmark/) use phase labels 0 (RS), 1 (O1) and 3 (O3). The [STEM data](data/stem/) include the source images, super-resolution maps and atomic-column positions. The [strain data](data/strain/) include the corresponding coordinates, references and results.

```sh
python -m pip install -r requirements.txt
python Code/demo.py --output build/example
python Code/benchmark.py --output build/benchmark
python Code/reproduce_strain.py --output build/strain
python Code/supplementary.py --output build/supplementary
```

For a different field, pass its coordinate CSV with `--coordinates`. Use `--model model/logistic_regression.json` or `--model model/kmeans.json` to select a comparison model.
