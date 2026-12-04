"""Focused behavior checks for correction-family repair, not model training."""
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data_groups import build_family_index, normalized, resolve_corrected_text
from scripts import prepare_data


class CorrectionIdentityTests(unittest.TestCase):
    def test_correction_boundaries_follow_unique_source_evidence(self):
        examples = [
            # Missing words may require spaces, while a missing letter must stay inside its word.
            ("Jag hoppas att allt bra med dig.", "bra", "", "är", "Jag hoppas att allt är bra med dig."),
            ("Jag har en kat.", ".", "", "t", "Jag har en katt."),
            ("Han bor i Stokholm.", "Stokholm", "Stokholm", "Stockholm", "Han bor i Stockholm."),
            ("Jag gillar att att läsa.", "att", "att", "", "Jag gillar att läsa."),
        ]
        for text, position, incorrect, correction, positive in examples:
            with self.subTest(text=text):
                start = text.index(position)
                canonical, _ = resolve_corrected_text(text, start, start + len(incorrect),
                                                      correction, {normalized(positive)})
                self.assertEqual(canonical, normalized(positive))

    def test_ambiguous_or_unattested_correction_keeps_direct_reconstruction(self):
        text = "Vi såg en man."
        start = text.index("man")
        for positives in [set(), {"vi såg en storman.", "vi såg en stor man."}]:
            with self.subTest(positives=positives):
                canonical, direct = resolve_corrected_text(text, start, start, "stor", positives)
                self.assertEqual(canonical, direct)
                self.assertEqual(direct, "vi såg en storman.")


class SplitIntegrityTests(unittest.TestCase):
    def test_prior_direct_identity_is_retained_as_a_conservative_family_alias(self):
        training = [{"id": "train", "text": "first", "group_id": "new-canonical"}]
        heldout = [{"id": "test", "text": "last", "group_id": "prior-direct"}]
        families = build_family_index(training + heldout, {"train": "prior-direct"})
        kept, _ = prepare_data.exclude_overlap(training, {families["last"]}, families)
        self.assertEqual(kept, [])

    def test_cross_source_alias_bridge_remains_connected_after_local_filtering(self):
        training = [{"id": "train", "text": "first", "group_id": "A"}]
        bridges = [{"id": "bridge1", "text": "alias", "group_id": "A"},
                   {"id": "bridge2", "text": "alias", "group_id": "B"}]
        heldout = [{"id": "test", "text": "last", "group_id": "B"}]
        families = build_family_index(training + bridges + heldout)
        kept, removed_families = prepare_data.exclude_overlap(training, {families["last"]}, families)
        self.assertEqual(kept, [])
        self.assertEqual(removed_families, 1)

    @staticmethod
    def raw_record(text, *, start=None, stop=None, correction=None):
        return {"sentence": text, "label": "correct" if start is None else "incorrect", "meta": {
            "error_span": {"start": start, "stop": stop},
            "confusion_pair": {"incorrect_span": None if start is None else text[start:stop], "correction": correction},
            "error_label": "" if start is None else "M", "data_source": "Dalaj.v.2 -- SweLL gold",
        }}

    def test_complete_preparation_drops_leaked_training_family_preserves_tests_and_replays(self):
        wrong = "Jag hoppas att allt bra med dig."
        correct = "Jag hoppas att allt är bra med dig."
        typo = "Jag hoppas att allt är brä med dig."
        original = {
            "train": [self.raw_record(wrong, start=20, stop=20, correction="är"),
                      self.raw_record("Vi läser idag.")],
            "dev": [self.raw_record("Vädret är fint idag.")],
            "test": [self.raw_record(correct), self.raw_record(typo, start=typo.index("brä"),
                      stop=typo.index("brä") + 3, correction="bra")],
        }
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, "w") as archive:
            for split, examples in original.items():
                archive.writestr(f"dalaj-ged-superlim/dalaj-ged-superlim_{split}.jsonl",
                                 "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in examples))
        archive_bytes = stream.getvalue()
        starter_train = [
            {"id": 1, "text": "En fågel sjunger.", "score": 0.95, "label": "good", "group": "a", "error": ""},
            {"id": 2, "text": "Han promenerar hem.", "score": 0.95, "label": "good", "group": "b", "error": ""},
        ]
        starter_test_bytes = b'{"id": 10, "text": "Det regnar ute."}\n'
        starter_labels = b'{"id": 10, "score": 0.95, "label": "good"}\n'
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "data/raw").mkdir(parents=True)
            (root / "data/raw/dalaj-ged-superlim.zip").write_bytes(archive_bytes)
            upstream = root / "upstream/data"
            upstream.mkdir(parents=True)
            (upstream / "train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in starter_train), encoding="utf-8")
            (upstream / "test.jsonl").write_bytes(starter_test_bytes)
            (upstream / "test_labels.jsonl").write_bytes(starter_labels)
            with patch.dict(prepare_data.EXPECTED_COUNTS, {k: len(v) for k, v in original.items()}, clear=True), \
                 patch.dict(prepare_data.EXPECTED_STARTER_COUNTS, {"train": 2, "test": 1}, clear=True), \
                 patch.object(prepare_data, "DALAJ_SHA256", hashlib.sha256(archive_bytes).hexdigest()):
                summary = prepare_data.prepare(root, 42, False)
                processed = root / "data/processed"
                train = prepare_data.read_jsonl((processed / "train.jsonl").read_bytes(), "test/train")
                tests = prepare_data.read_jsonl((processed / "test.jsonl").read_bytes(), "test/test")
                self.assertEqual([r["text"] for r in train], ["Vi läser idag."])
                self.assertEqual([r["text"] for r in tests], [correct, typo])
                self.assertEqual([r["label"] for r in tests], ["correct", "incorrect"])
                self.assertEqual(tests[0]["group_id"], tests[1]["group_id"])
                self.assertEqual(summary["splits"]["train"]["overlap_rows_removed"], 1)
                self.assertEqual((processed / "starter_test.jsonl").read_bytes(), starter_test_bytes)
                self.assertEqual((processed / "starter_test_labels.jsonl").read_bytes(), starter_labels)
                first = {p.name: p.read_bytes() for p in processed.iterdir()}
                prepare_data.prepare(root, 42, False)
                self.assertEqual(first, {p.name: p.read_bytes() for p in processed.iterdir()})


if __name__ == "__main__":
    unittest.main()
