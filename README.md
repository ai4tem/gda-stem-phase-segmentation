# STEM phase segmentation in lithium-ion battery cathodes

Gaussian discriminant analysis (GDA), logistic regression and K-means classify each quadrilateral mesh cell as RS, O1 or O3 from two dimensionless descriptors, `f1` and `f2`.

## Run

Use Python 3.11. The fitted classifiers are in `model/`, the training and evaluation CSVs in `data/benchmark/`, and the Figure 4 coordinates and strain results in `data/strain/`. In the benchmark CSVs, phase labels are 0 (RS), 1 (O1) and 3 (O3).

```sh
python -m pip install -r requirements.txt
python Code/demo.py --output build/example
python Code/benchmark.py --output build/benchmark
python Code/reproduce_strain.py --output build/strain
python Code/supplementary.py --output build/supplementary
```

For a different field, pass `--image` and `--coordinates` to the demo. Use `--model model/logistic_regression.json` or `--model model/kmeans.json` to select a comparison model.
