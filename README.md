# Swedish grammaticality scoring

This fine-tuned Scandinavian ModernBERT-base model scores Swedish sentences and passages from 0 to 1. For example, it scores “Jag bor i en hus.” at 0.03 and “Jag bor i ett hus.” at nearly 1.00. The noun *hus* takes the article *ett*. Both inputs include the final period, which can affect the model’s judgment.

## Score a text

From the repository root, install the dependencies with Python 3.13 and run:

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python predict.py --input test.jsonl --output scores.jsonl
```

Each input line contains an ID and text, for example `{"id": "a", "text": "Jag bor i ett hus."}`. Each output line has the same ID and a numeric score, in input order. To use the supplied examples, replace `test.jsonl` with `upstream/data/test.jsonl`. The predictor loads the pinned Hugging Face checkpoint on first use, or a local checkpoint from `models/final/` or `--model PATH`.

## Results and model choice

| Public starter set (120 texts) | Spearman | ROC-AUC | Texts/min |
| --- | ---: | ---: | ---: |
| Supplied frozen-encoder baseline | 0.528 | 0.783 | 1,350 |
| Fine-tuned ModernBERT-base | 0.736 | 0.946 | 2,762 |

Spearman measures agreement with the supplied grades. ROC-AUC measures how often a correct text outranks an incorrect one. Speed includes loading cached weights and writing predictions on an Apple M6 CPU with four threads. Some public starter texts have close relatives in the training data.

I selected epoch 5 using learner-only validation ROC-AUC because all coursebook examples were labeled correct. Comparing learner writing with its corrections removes the easy comparisons based on source. The output is an uncalibrated estimate of grammatical acceptability.

## Reproduce training and evaluation

```sh
python scripts/prepare_data.py --root . --seed 42
python train.py --config configs/train.json --device mps
```

Preparation checks the source archive and groups related sentences before splitting. The configuration pins the pretrained encoder and sets the training seed. Use `--device cpu` or `--device cuda` on other hardware.

Run the assignment evaluator with the selected checkpoint:

```sh
GRAMMAR_DEVICE=cpu python upstream/evaluate.py --repo . --input upstream/data/test.jsonl --labels upstream/data/test_labels.jsonl --output scores.jsonl
```

To reproduce the baseline comparison and the separate DaLAJ learner evaluation:

```sh
python scripts/train_baseline.py
python scripts/evaluate_final.py --device cpu --reports-dir reports/reproduced
```

The [training experiments](experiments/README.md) compare freezing the encoder, increasing its size, and training with synthetic examples. The [passage comparison](diagnostics/svdiag_v1/README.md) evaluates ways of grading longer texts.

## Tests

Run `python -m pytest -q` after installation. Set `SWEDISH_MODEL_DIR` to a local checkpoint to include the test of the trained scorer.

## Sources

- The original evaluator, baseline, and starter examples are in `upstream/`. [Assignment and pinned starter code](https://github.com/nicher92/swedish_correctness_classifier/tree/a3f4f81b16694473f528975f20939e4ca586c88a)
- The pretrained encoder is distributed under Apache 2.0. [Scandinavian ModernBERT-base](https://huggingface.co/AI-Sweden-Models/ModernBERT-base/tree/0f57df5ae19c48f1a9ada66b142026c3ac5aae49)
- DaLAJ-GED supplies learner errors, corrections, and coursebook sentences under CC BY 4.0. [Volodina et al. (2023)](https://aclanthology.org/2023.nlp4call-1.11/)
