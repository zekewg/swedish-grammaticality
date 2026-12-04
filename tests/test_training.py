"""Focused mathematical checks for source weighting and checkpoint selection."""
from collections import defaultdict
import json
from types import SimpleNamespace
from unittest.mock import Mock
import unittest


import torch

import train


class TrainingMathTests(unittest.TestCase):
    def rows(self):
        groups = [("dalaj_learner", "correct", 2), ("dalaj_learner", "incorrect", 6),
                  ("dalaj_coursebook", "correct", 4), ("starter", "correct", 1),
                  ("starter", "incorrect", 2)]
        return [{"source": source, "label": label,
                 "score": (0.95 if label == "correct" else 0.4) if source == "starter"
                          else float(label == "correct")}
                for source, label, count in groups for _ in range(count)]

    def test_none_preserves_every_example_weight(self):
        rows = self.rows()
        weights, metadata = train.training_weights(rows, "none")
        self.assertEqual(weights, [1.0] * len(rows))
        self.assertEqual(metadata["total_weight"], len(rows))

    def test_learner_80_has_exact_declared_mass_and_starter_weight(self):
        rows = self.rows()
        weights, metadata = train.training_weights(rows, "learner_80")
        masses = defaultdict(float)
        for row, weight in zip(rows, weights, strict=True):
            if row["source"] == "starter":
                self.assertEqual(weight, 1.0)
            else:
                masses[(row["source"], row["label"])] += weight
        total = sum(masses.values())
        self.assertAlmostEqual(total, 12.0)
        self.assertAlmostEqual(masses[("dalaj_learner", "correct")] / total, .4)
        self.assertAlmostEqual(masses[("dalaj_learner", "incorrect")] / total, .4)
        self.assertAlmostEqual(masses[("dalaj_coursebook", "correct")] / total, .2)
        self.assertAlmostEqual(sum(weights) / len(rows), 1.0)
        self.assertAlmostEqual(metadata["total_weight"], len(rows))

    def test_weighted_accumulation_matches_single_effective_batch_gradient(self):
        rows = self.rows()
        weights, _ = train.training_weights(rows, "learner_80")
        inputs = torch.randn(len(rows), 3, generator=torch.Generator().manual_seed(731))
        parameter = torch.tensor([.3, -.2, .1], requires_grad=True)
        group = [[0, 1], [2, 3, 4, 5, 8], [12, 13, 14]]
        selected = [i for indices in group for i in indices]
        targets = torch.tensor([rows[i]["score"] for i in selected])
        weight = torch.tensor([weights[i] for i in selected])
        losses = torch.nn.functional.binary_cross_entropy_with_logits(
            inputs[selected] @ parameter, targets, reduction="none")
        reference = (losses * weight).sum()
        expected, = torch.autograd.grad(reference / len(selected), parameter)

        # Only substitute the encoder and padding. The trainer runs its real backward loop.
        tokenizer = Mock()
        tokenizer.pad.side_effect = lambda features, **kwargs: {"x": torch.stack(features)}
        model = lambda x: SimpleNamespace(logits=(x @ parameter).unsqueeze(1))
        loss_sum, weight_sum, count = train.backward_group(
            model, tokenizer, inputs, rows, weights, group, torch.device("cpu"), 1, 0)
        torch.testing.assert_close(parameter.grad, expected)
        self.assertAlmostEqual(loss_sum, reference.item(), places=5)
        self.assertAlmostEqual(weight_sum, weight.sum().item(), places=5)
        self.assertEqual(count, len(selected))

    def test_configured_selection_uses_learner_auc_from_validation_predictions(self):
        config = json.loads((train.ROOT / "configs/train.json").read_text())
        rows = [
            {"source": "dalaj_learner", "label": "correct", "score": 1.0},
            {"source": "dalaj_learner", "label": "incorrect", "score": 0.0},
            {"source": "dalaj_coursebook", "label": "correct", "score": 1.0},
        ]
        # The learner positive ranks below its negative, the coursebook positive above it.
        features = [{"input_ids": [value]} for value in [-2, -1, 2]]
        tokenizer = Mock()
        tokenizer.pad.side_effect = lambda items, **kwargs: {
            "input_ids": torch.tensor([item["input_ids"] for item in items], dtype=torch.float32)}
        model = Mock(side_effect=lambda input_ids: SimpleNamespace(logits=input_ids))
        validation, _ = train.evaluate(model, tokenizer, features, rows, torch.device("cpu"), 2, 1)
        self.assertEqual(validation["roc_auc"], .5)
        self.assertEqual(train.selection_value(validation, config["selection_metric"]), 0.0)


if __name__ == "__main__":
    unittest.main()
