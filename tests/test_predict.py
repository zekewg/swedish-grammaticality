"""Checks for the prediction interface, Swedish sentence boundaries and passage scoring."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from predict import main, resolve_model, score_jsonl
from src.scoring import POLICIES, Scorer, split_sentences, tokenize_policy, tokenize_windows


class FixedScorer:
    def __init__(self, value: float = 0.75) -> None:
        self.value = value

    def score(self, texts: list[str]) -> list[float]:
        return [self.value] * len(texts)


class PredictionContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / "input.jsonl"
        self.target = self.root / "scores.jsonl"

    def write(self, records: list[dict]) -> None:
        self.source.write_text(
            "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
            encoding="utf-8",
        )

    def test_ids_order_duplicates_unicode_and_blank_texts(self) -> None:
        ids = ["åäö", 12, 1.5, None, True, [1, "å"], {"value": [False, 2]}, "duplicate", "duplicate"]
        by_text = {f"Mening {n} på svenska.": n / 10 for n in range(1, 10)}
        records = [{"id": value, "text": text} for value, text in zip(ids, by_text, strict=True)]
        records.insert(2, {"id": "empty", "text": " \t\n "})
        self.write(records)
        scorer = Mock()
        scorer.score.side_effect = lambda texts: [by_text[text] for text in texts]
        self.assertEqual(score_jsonl(self.source, self.target, lambda: scorer, record_batch_size=3), 10)
        actual = [json.loads(line) for line in self.target.read_text(encoding="utf-8").splitlines()]
        expected = [{"id": row["id"], "score": by_text.get(row["text"], 0.0)} for row in records]
        self.assertEqual(actual, expected)
        self.assertEqual([type(row["id"]) for row in actual], [type(row["id"]) for row in records])

    def test_late_invalid_input_never_publishes_partial_output(self) -> None:
        self.source.write_text('{"id": 1, "text": "Hej."}\nnot json\n', encoding="utf-8")
        for previous in [None, b"previous result\n"]:
            with self.subTest(previous=previous):
                if previous is not None:
                    self.target.write_bytes(previous)
                with self.assertRaisesRegex(ValueError, "Input line 2"):
                    score_jsonl(self.source, self.target, FixedScorer, record_batch_size=1)
                actual = self.target.read_bytes() if self.target.exists() else None
                self.assertEqual(actual, previous)
                self.assertFalse(list(self.root.glob("*.tmp")))

    def test_invalid_model_scores_preserve_output(self) -> None:
        self.write([{"id": "x", "text": "Hej."}])
        for value in [float("nan"), float("inf"), -0.1, 1.1, True]:
            with self.subTest(value=value):
                self.target.write_bytes(b"untouched")
                with self.assertRaises(ValueError):
                    score_jsonl(self.source, self.target, lambda: FixedScorer(value))
                self.assertEqual(self.target.read_bytes(), b"untouched")

    def test_model_must_return_exactly_one_score_per_text(self) -> None:
        self.write([{"id": 1, "text": "Hej."}])
        scorer = Mock()
        scorer.score.return_value = []
        with self.assertRaisesRegex(ValueError, "0 scores for 1 texts"):
            score_jsonl(self.source, self.target, lambda: scorer)
        self.assertFalse(self.target.exists())

    def test_model_resolution_prefers_explicit_then_local_then_pinned_publication(self) -> None:
        configs = self.root / "configs"
        configs.mkdir()
        metadata = configs / "submission.json"
        metadata.write_text('{"model_id":null,"revision":null}')
        with self.assertRaisesRegex(ValueError, "No local models/final"):
            resolve_model(None, repo_root=self.root)

        model_id, revision = "example/swedish-model", "abcdef01" * 5
        metadata.write_text(json.dumps({"model_id": model_id, "revision": revision}))
        self.write([{"id": 1, "text": "Hej."}])
        with patch("predict.REPO_ROOT", self.root), patch("predict.Scorer", return_value=FixedScorer()) as create:
            self.assertEqual(main(["--input", str(self.source), "--output", str(self.target)]), 0)
            self.assertEqual(create.call_args.args, (model_id,))
            self.assertEqual(create.call_args.kwargs["revision"], revision)

        local = self.root / "models" / "final"
        local.mkdir(parents=True)
        self.assertEqual(resolve_model(None, repo_root=self.root), (str(local), None))
        self.assertEqual(resolve_model(str(configs), repo_root=self.root), (str(configs.resolve()), None))
        self.assertEqual(resolve_model("other/model", repo_root=self.root), ("other/model", None))

    def test_saved_policy_and_explicit_cli_override(self) -> None:
        self.write([{"id": "one", "text": "Hej."}])
        settings = self.root / "inference.json"
        settings.write_text(json.dumps({"policy": "sentences", "whole_text_max_length": 512}))
        common = ["--input", str(self.source), "--output", str(self.target),
                  "--model", str(self.root), "--inference-config", str(settings)]
        for flags, policy in [([], "sentences"), (["--policy", "token_windows"], "token_windows")]:
            with self.subTest(flags=flags), patch("predict.Scorer", return_value=FixedScorer()) as create:
                self.assertEqual(main(common + flags), 0)
                self.assertEqual(create.call_args.kwargs["policy"], policy)
                self.assertEqual(create.call_args.kwargs["whole_text_max_length"], 512)


class SentenceSegmentationTests(unittest.TestCase):
    def test_abbreviations_initials_and_decimal(self) -> None:
        text = "Dr. A. Andersson kommer kl. 3.14. Han tar t.ex. en bok."
        self.assertEqual([part.strip() for part in split_sentences(text)], [
            "Dr. A. Andersson kommer kl. 3.14.", "Han tar t.ex. en bok.",
        ])

    def test_quotes_and_attribution(self) -> None:
        self.assertEqual([part.strip() for part in split_sentences('Hon säger: ”Hej!” Sedan går hon.')],
                         ['Hon säger: ”Hej!”', 'Sedan går hon.'])
        self.assertEqual([part.strip() for part in split_sentences('”Hej!” sade hon. Sedan gick hon.')],
                         ['”Hej!” sade hon.', 'Sedan gick hon.'])

    def test_every_character_is_retained_even_without_recognized_boundaries(self) -> None:
        for text in ["", " \t", "åäö okänd🙂text utan sluttecken", "Först.\n\nSedan?\tSist!  ",
                     "En halv... tanke utan slut", "\n\nFragment\n\nNästa fragment", "t.ex. utan punkt"]:
            with self.subTest(text=text):
                self.assertEqual("".join(split_sentences(text)), text)


# A tiny checkpoint keeps tokenization and CPU inference tests offline.
class TinyCheckpointTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        import torch
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from tokenizers.processors import TemplateProcessing
        from transformers import BertConfig, BertForSequenceClassification, PreTrainedTokenizerFast

        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        vocabulary = {word: i for i, word in enumerate(
            ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "hej", "svenska", "är", "bra", "slutet", "."]
        )}
        backend = Tokenizer(WordLevel(vocabulary, unk_token="[UNK]"))
        backend.pre_tokenizer = Whitespace()
        backend.post_processor = TemplateProcessing(
            single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)]
        )
        cls.tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]",
            cls_token="[CLS]", sep_token="[SEP]",
        )
        cls.tokenizer.save_pretrained(cls.root)
        torch.manual_seed(7)
        config = BertConfig(
            vocab_size=len(vocabulary), hidden_size=16, num_hidden_layers=1,
            num_attention_heads=2, intermediate_size=32, max_position_embeddings=64,
            num_labels=1, problem_type="multi_label_classification", pad_token_id=0,
        )
        BertForSequenceClassification(config).save_pretrained(cls.root)

    def test_remote_revision_reaches_all_checkpoint_loaders(self) -> None:
        from transformers import BertConfig

        model_id, revision = "example/swedish-model", "abcdef01" * 5
        with (
            patch("transformers.AutoTokenizer.from_pretrained", return_value=self.tokenizer) as tokenizer,
            patch("transformers.AutoConfig.from_pretrained", return_value=BertConfig.from_pretrained(self.root)) as config,
            patch("transformers.AutoModelForSequenceClassification.from_pretrained") as model,
        ):
            Scorer(model_id, revision=revision, device="cpu", max_length=8, stride=2)
        for loader in (tokenizer, config, model):
            self.assertEqual(loader.call_args.args, (model_id,))
            self.assertEqual(loader.call_args.kwargs["revision"], revision)

    def test_overflow_counts_overlap_once_and_preserves_special_tokens_and_suffix(self) -> None:
        for length in [1, 5, 6, 7, 12, 13, 2003]:
            for overlap in [0, 2, 5]:
                with self.subTest(length=length, overlap=overlap):
                    text = "hej " * (length - 1) + "slutet"
                    windows = list(tokenize_windows(self.tokenizer, text, max_length=8, stride=overlap))
                    self.assertEqual(sum(weight for _, weight in windows), length)
                    self.assertEqual(windows[-1][0]["input_ids"][-2], 8)
                    self.assertTrue(all(feature["input_ids"][0] == 2 and feature["input_ids"][-1] == 3 for feature, _ in windows))
                    self.assertTrue(all(0 < weight <= len(feature["input_ids"]) - 2 <= 6 for feature, weight in windows))

    def test_long_suffix_reaches_real_model_and_batches_are_consistent(self) -> None:
        scorer = Scorer(self.root, device="cpu", batch_size=3, max_length=8, stride=2)
        observed: list[list[int]] = []

        def observe(module, args, kwargs):
            observed.extend(kwargs["input_ids"].cpu().tolist())

        handle = scorer.model.register_forward_pre_hook(observe, with_kwargs=True)
        text = "hej " * 29 + "slutet"
        scores = scorer.score(["hej svenska", text, ""])
        handle.remove()
        self.assertTrue(any(8 in window for window in observed))
        self.assertGreater(len(observed), 2)
        self.assertTrue(all(math.isfinite(score) and 0 <= score <= 1 for score in scores))
        self.assertEqual(scores[2], 0.0)
        scorer.batch_size = 1
        single = scorer.score(["hej svenska", text, ""])
        for a, b in zip(scores, single, strict=True):
            self.assertAlmostEqual(a, b, places=6)

    def test_passage_score_weights_each_new_content_token_once(self) -> None:
        scorer = Scorer(self.root, policy="sentences", device="cpu", batch_size=2, max_length=8, stride=2)
        # The first sentence contributes 6 new tokens, then 2 beyond the overlap.
        # The second sentence contributes 2. Only the unit scores are supplied.
        passage = "hej hej hej hej hej hej slutet. bra."
        with patch.object(scorer, "_window_scores", side_effect=[[0.125, 0.875], [0.5]]):
            score, = scorer.score([passage])
        self.assertEqual(score, (6 * 0.125 + 2 * 0.875 + 2 * 0.5) / 10)

    def test_sentence_chunks_avoid_mid_sentence_cuts_and_keep_all_tokens(self) -> None:
        text = "hej svenska är bra. hej svenska är bra. slutet."
        for policy in ["sentence_chunks", "sentences"]:
            with self.subTest(policy=policy):
                units = list(tokenize_policy(self.tokenizer, text, policy=policy,
                                            max_length=8, stride=2, whole_text_max_length=64))
                self.assertEqual(len(units), 3)
                contents = [unit["input_ids"][1:-1] for unit, _ in units]
                self.assertEqual([token for part in contents for token in part],
                                 self.tokenizer(text, add_special_tokens=False)["input_ids"])
                self.assertTrue(all(part[-1] == 9 for part in contents))
                self.assertEqual(sum(weight for _, weight in units), 12)
        whole = list(tokenize_policy(self.tokenizer, text, policy="whole_text",
                                     max_length=8, stride=2, whole_text_max_length=64))
        self.assertEqual(len(whole), 1)
        fallback = list(tokenize_policy(self.tokenizer, text, policy="whole_text",
                                        max_length=8, stride=2, whole_text_max_length=8))
        self.assertEqual(len(fallback), 3)

    def test_overlong_sentence_falls_back_without_losing_suffix(self) -> None:
        text = "hej " * 29 + "slutet."
        expected = list(tokenize_windows(self.tokenizer, text, max_length=8, stride=2))
        for policy in ["sentence_chunks", "sentences"]:
            with self.subTest(policy=policy):
                actual = list(tokenize_policy(self.tokenizer, text, policy=policy,
                                             max_length=8, stride=2, whole_text_max_length=64))
                self.assertEqual(actual, expected)
                self.assertEqual(sum(weight for _, weight in actual), 31)
                self.assertEqual(actual[-1][0]["input_ids"][-3:-1], [8, 9])


@unittest.skipUnless(os.environ.get("SWEDISH_MODEL_DIR"), "Set SWEDISH_MODEL_DIR for real checkpoint integration.")
class RealCheckpointTests(unittest.TestCase):
    def test_cpu_sentences_passage_and_long_text(self) -> None:
        scorer = Scorer(os.environ["SWEDISH_MODEL_DIR"], policy="sentences", device="cpu", batch_size=2)
        first, second = "Jag bor i en hus. ", "Kommunen har beslutat att bygga en ny förskola."
        long_text = "Jag tycker att svenska är intressant. " * 100 + "Detta är slutet."
        texts = [first, second, "", first + second, long_text]
        scores = scorer.score(texts)
        self.assertEqual(len(scores), len(texts))
        self.assertTrue(all(math.isfinite(score) and 0 <= score <= 1 for score in scores))
        self.assertEqual(scores[2], 0.0)
        counts = [len(scorer.tokenizer(text, add_special_tokens=False)["input_ids"]) for text in (first, second)]
        expected = (counts[0] * scores[0] + counts[1] * scores[1]) / sum(counts)
        self.assertAlmostEqual(scores[3], expected, places=5)
        for policy in POLICIES:
            scorer.policy = policy
            with self.subTest(policy=policy):
                self.assertAlmostEqual(scorer.score([second])[0], scores[1], places=5)


if __name__ == "__main__":
    unittest.main()
