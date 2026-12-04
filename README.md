# Swedish grammaticality scoring

Install the dependencies with Python 3.13.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Starter

The original baseline, evaluator and example data are in `upstream/`. [Assignment and starter code](https://github.com/nicher92/swedish_correctness_classifier/tree/a3f4f81b16694473f528975f20939e4ca586c88a)

```sh
(cd upstream && python train.py && python evaluate.py)
```

## Baseline

Run `python scripts/train_baseline.py` from the repository root to fit the baseline with the pinned encoder.
