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

## Prepare the data

Run `python scripts/prepare_data.py --root . --seed 42` to prepare the training and evaluation splits. Related sentences stay in the same split. Run `python -m pytest -q` to check the split rules.

## Train the scorer

Run `python train.py --config configs/train.json --device cpu` after preparing the data. Use `--device mps` or `--device cuda` on supported hardware. The training configuration selects a checkpoint using learner-only validation ROC-AUC.

## Score a text

Place the trained checkpoint in `models/final/`. Run `python predict.py --input upstream/data/test.jsonl --output scores.jsonl` to score the supplied examples. Each output line keeps the input ID and gives a score from 0 to 1.

## Evaluate the scorer

Run `GRAMMAR_DEVICE=cpu python upstream/evaluate.py --repo . --input upstream/data/test.jsonl --labels upstream/data/test_labels.jsonl --output scores.jsonl` to score the public starter set. Use `python scripts/evaluate_final.py --device cpu --reports-dir reports/reproduced` after preparing the data and fitting both models.

## Passage scores

The [passage comparison](diagnostics/svdiag_v1/README.md) compares ways to combine sentence scores in longer texts.
