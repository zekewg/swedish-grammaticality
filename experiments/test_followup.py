"""Check experimental sampling, losses and frozen encoders."""
from __future__ import annotations

from collections import Counter
import math
import unittest

import torch

from experiments.train_followup import (
    LEVELS,
    configure_trainable,
    effective_groups,
    make_mixture,
    ordinal_pair_loss,
    pair_schedule,
)


class TrainingScheduleTests(unittest.TestCase):
    def test_effective_order_and_partial_group(self):
        features = [{"input_ids": list(range((i * 17) % 63 + 2))} for i in range(103)]
        full = effective_groups(features, 32, 1, 42)
        micro = effective_groups(features, 8, 4, 42)
        flatten = lambda groups: [[i for batch in group for i in batch] for group in groups]
        self.assertEqual(flatten(full), flatten(micro))
        self.assertEqual(sorted(i for group in flatten(full) for i in group), list(range(103)))
        self.assertEqual(sorted(map(len, flatten(full))), [7, 32, 32, 32])

    def test_matched_mixture_not_extra_steps(self):
        rows = [{"id": str(i), "text": f"original {i}", "score": float(i % 2),
                 "label": "correct" if i % 2 else "incorrect", "source": "dalaj_learner"}
                for i in range(36946)]
        weights = [0.5 + (i % 3) for i in range(len(rows))]
        families = [{"family_id": f"s{i}", **{v: f"{v} {i}" for v in ("clean", "mild", "severe")}}
                    for i in range(300)]
        common = {"synthetic_repeats": 4, "synthetic_replacement_count": 3600}
        a = make_mixture(rows, weights, families, common)
        b = make_mixture(rows, weights, families, {**common, "pairwise_coefficient": 0.1})
        self.assertEqual(a, b)
        self.assertEqual(len(a[0]), 36946)
        self.assertEqual(math.ceil(len(a[0]) / 32), 1155)
        self.assertEqual(sum(r["source"] == "synthetic" for r in a[0]), 3600)
        self.assertEqual(Counter(r["synthetic_family"] for r in a[0] if r["source"] == "synthetic"),
                         Counter({f"s{i}": 12 for i in range(300)}))
        for i, after in enumerate(a[0]):
            self.assertEqual(a[1][i], 1.0 if after["source"] == "synthetic" else weights[i])
        self.assertTrue(all(r["source"] != "synthetic" for r in rows))

    def test_pair_schedule_balances_families_and_cycles_relations(self):
        schedule = pair_schedule(300, 1155, 4, 31415)
        self.assertEqual(schedule, pair_schedule(300, 1155, 4, 31415))
        counts = Counter(family for batch in schedule for family, _, _ in batch)
        self.assertEqual(set(counts), set(range(300)))
        self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)
        expected = [("clean", "mild"), ("mild", "severe"), ("clean", "severe")]
        for family in counts:
            relations = [
                (LEVELS[better], LEVELS[worse]) for batch in schedule
                for index, better, worse in batch if index == family
            ]
            cycles = (expected * math.ceil(len(relations) / len(expected)))[:len(relations)]
            self.assertEqual(relations, cycles)
        self.assertTrue(all(len(batch) == 4 for batch in schedule))


class AutogradChanges(unittest.TestCase):
    def test_pair_loss_improves_better_and_worse_in_opposite_directions(self):
        logits = torch.tensor([[0.2, 0.4], [0.5, -0.2]], dtype=torch.float64, requires_grad=True)
        loss = ordinal_pair_loss(logits)
        loss.backward()
        self.assertTrue(bool((logits.grad[:, 0] < 0).all()))
        self.assertTrue(bool((logits.grad[:, 1] > 0).all()))
        torch.testing.assert_close(logits.grad[:, 0], -logits.grad[:, 1])
        shifted = ordinal_pair_loss(logits.detach() + 7)
        torch.testing.assert_close(loss.detach(), shifted)

    def test_frozen_encoder_unchanged_but_head_learns(self):
        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = torch.nn.Linear(3, 4)
                self.head = torch.nn.Linear(4, 1)
            @property
            def base_model(self):
                return self.encoder
            def forward(self, values):
                return self.head(self.encoder(values))
        model = Tiny()
        before = {k: v.detach().clone() for k, v in model.state_dict().items()}
        configure_trainable(model, True)
        self.assertTrue(all(not p.requires_grad for p in model.encoder.parameters()))
        self.assertTrue(all(p.requires_grad for p in model.head.parameters()))
        optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.2)
        model.train()
        model(torch.ones(2, 3)).sum().backward()
        optimizer.step()
        for key, value in model.state_dict().items():
            if key.startswith("encoder."):
                self.assertTrue(torch.equal(value, before[key]))
        self.assertFalse(torch.equal(model.head.bias, before["head.bias"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
