# Training comparisons

These experiments use the same evaluation splits to compare a fresh fine-tuned base run (`control_base`) with a frozen encoder (`frozen_base`), a larger encoder (`large_full`), and synthetic training examples. The two synthetic runs differ in whether training also rewards ranking the less flawed version higher (`aug_pair`) or uses the assigned grades alone (`aug_bce`).

After preparing the data as described in the main README, run a configuration from the repository root:

```sh
python experiments/train_followup.py --config experiments/configs/control_base.json --output models/control_base --device cpu
python experiments/evaluate_followup.py predict --name control_base --model models/control_base
```

Use the matching name for each configuration. Use `--device mps` or `--device cuda` for accelerated training. Before training with synthetic examples, run `python experiments/audit_data.py` to verify that the edits produce the specified sentences and screen for overlap with prepared data and diagnostic texts.

Score the selected checkpoint as well to reproduce the paired comparisons and CPU timings:

```sh
python experiments/evaluate_followup.py predict --name incumbent --model models/final
python experiments/evaluate_followup.py compare --names incumbent control_base frozen_base large_full aug_bce aug_pair
python experiments/evaluate_followup.py benchmark --names incumbent control_base frozen_base large_full aug_bce aug_pair
```

Predictions and metrics are saved under `experiments/results/`. The comparison resamples source families on the validation splits and the synthetic diagnostic panel. The panel’s rankings reflect the intended order of the edits. Add `--include-public` when predicting to also report public test results.
