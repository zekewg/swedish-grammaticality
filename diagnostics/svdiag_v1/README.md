# Passage diagnostics

Each annotated Swedish passage has a clean version and controlled edits. The
comparison counts how often adding an error lowers the score. Each split has
ten source passages. Their variants share sentences, and the expected order
comes from the edits rather than human ratings.

From the repository root, compare the four scoring policies on the development
passages:

```sh
python scripts/validate_inference.py --split development
```

The sentence-by-sentence policy gave the expected order in 57 of 58 development
comparisons. The next closest policy grouped sentences into longer chunks and
gave the expected order in 53. The submission records the selected policy in
`configs/inference.json`. To evaluate it on the separately reserved passages:

```sh
python scripts/validate_inference.py --split heldout_challenge
```

Both commands use the submission checkpoint. Pass `--model PATH` to use a local
checkpoint. Add `--output-dir reports/passage_development` to save the scores
and metrics, or `--include-validation` to also score the prepared DaLAJ and
starter validation sets. The text files in this folder record each edit as
`[original|replacement|error type]`.
