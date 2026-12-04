"""Diagnostic denominator and pairing checks using only synthetic labeled rows."""
import json
import math
import unittest

from scripts.evaluate_final import evaluate_metrics, negative_error_metrics, pair_accuracy, source_diagnostics


def row(label, *, source="learner", group="group", error=""):
    return {"label": label, "score": float(label in {"correct", "good"}),
            "source": source, "group_id": group, "error_type": error}


class EvaluationDiagnosticsTests(unittest.TestCase):
    def test_confusion_arithmetic_and_existing_primary_metrics(self):
        rows = [row("correct") for _ in range(3)] + [row("incorrect") for _ in range(5)]
        result = evaluate_metrics(rows, [.9, .5, .2, .8, .6, .4, .1, 0])
        self.assertEqual(result["confusion_at_0_5"], {"true_positive": 2, "false_negative": 1,
                                                    "true_negative": 3, "false_positive": 2})
        self.assertEqual((result["positives"], result["negatives"]), (3, 5))
        self.assertAlmostEqual(result["positive_recall_at_0_5"], 2 / 3)
        self.assertAlmostEqual(result["negative_recall_at_0_5"], 3 / 5)
        self.assertAlmostEqual(result["balanced_accuracy_at_0_5"], 19 / 30)
        self.assertAlmostEqual(result["mcc_at_0_5"], 4 / math.sqrt(240))
        self.assertAlmostEqual(result["roc_auc"], 2 / 3)
        self.assertAlmostEqual(result["mae"], 3.3 / 8)
        self.assertEqual(result["accuracy_at_0_5"], 5 / 8)

    def test_spearman_ranks_graded_targets_within_one_binary_label(self):
        rows = [dict(row("poor"), score=grade) for grade in (.16, .32, .24)]
        result = evaluate_metrics(rows, [.2, .3, .4])
        self.assertAlmostEqual(result["spearman"], .5)
        self.assertIsNone(result["roc_auc"])

    def test_single_class_is_explicit_and_constant_predictions_are_finite(self):
        result = evaluate_metrics([row("correct"), row("correct")], [.9, .2])
        for key in ["roc_auc", "spearman", "balanced_accuracy_at_0_5", "mcc_at_0_5", "negative_recall_at_0_5"]:
            self.assertIsNone(result[key])
        self.assertEqual(result["positive_recall_at_0_5"], .5)
        constant = evaluate_metrics([row("correct"), row("incorrect")], [.5, .5])
        self.assertEqual(constant["mcc_at_0_5"], 0)
        self.assertEqual(constant["balanced_accuracy_at_0_5"], .5)
        self.assertIsNone(constant["spearman"])
        json.dumps({"single_class": result, "constant": constant}, allow_nan=False)

    def test_source_oracle_uses_per_source_majorities_including_ties(self):
        rows = [row(label, source="learner") for label in ["correct", "incorrect", "incorrect", "incorrect"]]
        rows += [row("correct", source="coursebook") for _ in range(2)]
        rows += [row(label, source="other") for label in ["correct", "incorrect"]]
        result = source_diagnostics(rows)
        self.assertEqual(result["source_class_counts"]["learner"], {"n": 4, "positives": 1, "negatives": 3})
        oracle = result["source_only_oracle"]
        self.assertEqual((oracle["n"], oracle["correct"], oracle["accuracy"]), (8, 6, .75))
        self.assertEqual(oracle["predicted_label_by_source"], {"coursebook": "correct", "learner": "incorrect", "other": "correct"})

    def test_pairing_preserves_mean_positive_rule_and_error_denominators(self):
        rows = [row("correct", group="one"), row("correct", group="one"),
                row("incorrect", group="one", error="O"), row("incorrect", group="one", error="O"),
                row("incorrect", group="one", error="M"), row("correct", group="two"),
                row("incorrect", group="two", error="M"), row("incorrect", group="two", error="O"),
                row("incorrect", group="unpaired_negative", error="L"),
                row("correct", group="unpaired_positive", error="O")]
        scores = [.7, .9, .2, .8, .9, .4, .5, .1, .6, .7]
        paired = pair_accuracy(rows, scores)
        self.assertEqual([paired[key] for key in ["paired_comparisons", "paired_wins", "paired_ties", "paired_losses",
                                                 "paired_groups_with_both_labels"]], [5, 2, 1, 2, 2])
        self.assertEqual(paired["pairwise_accuracy"], .5)
        orthography = paired["paired_by_error_code"]["O"]
        self.assertEqual(orthography["paired_comparisons"], 3)
        self.assertEqual(orthography["paired_groups_with_both_labels"], 2)
        self.assertAlmostEqual(orthography["pairwise_accuracy"], 2.5 / 3)
        self.assertEqual(paired["paired_by_error_code"]["M"]["paired_losses"], 2)
        self.assertNotIn("L", paired["paired_by_error_code"])
        errors = negative_error_metrics(rows, scores)
        self.assertEqual(errors["O"], {"n": 3, "false_acceptances_at_0_5": 1, "correct_rejections_at_0_5": 2,
                                       "false_acceptance_rate_at_0_5": 1 / 3})
        self.assertEqual(errors["M"]["false_acceptance_rate_at_0_5"], 1)
        self.assertEqual(errors["L"]["n"], 1)
        self.assertNotIn("roc_auc", errors["O"])

    def test_unpaired_and_missing_codes_do_not_invent_comparisons(self):
        rows = [row("incorrect", group="a", error=None), row("correct", group="b")]
        paired = pair_accuracy(rows, [.5, .8])
        self.assertEqual(paired["paired_comparisons"], 0)
        self.assertEqual(paired["paired_groups_with_both_labels"], 0)
        self.assertIsNone(paired["pairwise_accuracy"])
        self.assertEqual(paired["paired_by_error_code"], {})
        self.assertEqual(negative_error_metrics(rows, [.5, .8])["unspecified"]["false_acceptances_at_0_5"], 1)

    def test_bad_lengths_and_nonfinite_scores_fail_before_metrics(self):
        rows = [row("correct"), row("incorrect")]
        for predictions in [[.1], [.1, float("nan")], [.1, 1.1], [True, .2]]:
            with self.subTest(predictions=predictions), self.assertRaises(ValueError):
                evaluate_metrics(rows, predictions)


if __name__ == "__main__":
    unittest.main()
