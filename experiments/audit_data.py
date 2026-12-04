"""Check that synthetic edits reconstruct each variant and screen for overlap with the prepared data."""
from collections import Counter, defaultdict
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.prepare_data import read_jsonl
from src.data_groups import normalized


def synthetic_texts(families):
    texts = []
    if len(families) != 300 or len({f["family_id"] for f in families}) != 300:
        raise ValueError("Expected 300 distinct synthetic training families")
    for family in families:
        for level in ("clean", "mild", "severe"):
            key = family["family_id"] + ":" + level
            text = family["clean"]
            edits = [] if level == "clean" else family["edits_" + level]
            for edit in edits:
                if text.count(edit["before"]) != 1:
                    raise ValueError(f"Edit has no unique match: {key} {edit}")
                text = text.replace(edit["before"], edit["after"], 1)
            if text != family[level]:
                raise ValueError(f"Edits do not reconstruct {key}")
            texts.append((key, normalized(text)))
    if len({text for _, text in texts}) != 900:
        raise ValueError("Expected 900 distinct synthetic training texts")
    return texts


def find_overlap(train, references):
    """Retrieve the 50 nearest candidates by rare-word count, then measure lexical and character overlap."""
    lookup, index = defaultdict(list), defaultdict(list)
    word_sets = []
    for i, (identifier, text) in enumerate(references):
        lookup[text].append(identifier)
        words = set(re.findall(r"[a-zåäö]+", text))
        word_sets.append(words)
        for word in words:
            if len(word) > 3:
                index[word].append(i)
    exact, near = [], []
    for identifier, text in train:
        exact.extend({"synthetic": identifier, "reference": key} for key in lookup.get(text, ()))
        words = set(re.findall(r"[a-zåäö]+", text))
        candidates = Counter()
        for word in sorted(words):
            postings = index.get(word, ())
            if len(postings) <= 2000:
                candidates.update(postings)
        for i, _ in candidates.most_common(50):
            jaccard = len(words & word_sets[i]) / max(1, len(words | word_sets[i]))
            if jaccard >= .55:
                key, other = references[i]
                ratio = SequenceMatcher(None, text, other, autojunk=False).ratio()
                if ratio >= .85:
                    near.append({"synthetic": identifier, "reference": key, "word_jaccard": jaccard, "character_ratio": ratio})
    return exact, near


def main():
    folder = ROOT / "experiments/data"
    training_data = (folder / "synthetic_families.jsonl").read_bytes()
    panel_data = (folder / "fresh_panel.jsonl").read_bytes()
    families = read_jsonl(training_data, "synthetic_families")
    panel = read_jsonl(panel_data, "fresh_panel")
    train = synthetic_texts(families)
    if Counter(f["kind"] for f in panel) != {"sentence": 24, "paragraph": 24}:
        raise ValueError("Expected 24 sentence and 24 paragraph families")
    fresh = [(family["family_id"] + ":" + variant["variant_id"], normalized(variant["text"]))
             for family in panel for variant in family["variants"]]
    if len(fresh) != 172 or len({text for _, text in fresh}) != 172:
        raise ValueError("Expected 172 distinct diagnostic texts")

    originals = []
    for name in ("train", "validation", "test", "starter_train", "starter_validation", "starter_test"):
        path = ROOT / "data/processed" / (name + ".jsonl")
        contents = path.read_bytes()
        rows = read_jsonl(contents, name)
        originals.extend((name + ":" + str(row["id"]), normalized(row["text"])) for row in rows)
    exact, near = find_overlap(train, originals + fresh)
    original_texts = {text for _, text in originals}
    fresh_overlap = [key for key, text in fresh if text in original_texts]
    if exact or near or fresh_overlap:
        print(json.dumps({"exact_matches": exact, "near_matches": near,
                          "panel_matches": fresh_overlap}, ensure_ascii=False, indent=2))
        raise SystemExit("Review overlap candidates before training")
    print(f"Checked {len(train)} training variants and {len(fresh)} diagnostic texts; no overlap flagged.")


if __name__ == "__main__":
    main()
