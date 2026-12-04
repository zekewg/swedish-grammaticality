#!/usr/bin/env python3
"""Prepare fixed training, validation and test splits."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import io
import json
from pathlib import Path
import random
import shutil
import sys
import urllib.request
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data_groups import build_family_index, normalized, resolve_corrected_text


DALAJ_URL = (
    "https://svn.spraakbanken.gu.se/sb-arkiv/pub/dalaj/"
    "dalaj-ged-superlim/dalaj-ged-superlim.zip"
)
DALAJ_SHA256 = "7f40e1ea3ac11bb33263d1b81f4158ff9b438d3263006362247072acf95f0146"
EXPECTED_COUNTS = {"train": 35581, "dev": 4702, "test": 4371}
EXPECTED_STARTER_COUNTS = {"train": 478, "test": 120}
SCHEMA = {"id", "text", "score", "label", "group_id", "source", "error_type"}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def group_id(corrected: str) -> str:
    return sha256(normalized(corrected).encode("utf-8"))


def read_jsonl(data: bytes, name: str) -> list[dict]:
    rows = []
    for line_number, line in enumerate(data.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{name}:{line_number}: invalid JSON") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{name}:{line_number}: expected an object")
        rows.append(row)
    return rows


def pinned_archive(path: Path) -> bytes:
    if path.exists():
        data = path.read_bytes()
    else:
        print(f"Downloading the pinned source: {DALAJ_URL}", flush=True)
        request = urllib.request.Request(DALAJ_URL, headers={"User-Agent": "grammaticality-data/1.0"})
        with urllib.request.urlopen(request, timeout=60) as response:
            data = response.read(16 * 1024 * 1024 + 1)
        if len(data) > 16 * 1024 * 1024:
            raise ValueError("Source archive exceeds the expected size limit")
    actual = sha256(data)
    if actual != DALAJ_SHA256:
        raise ValueError(f"DaLAJ SHA-256 mismatch: expected {DALAJ_SHA256}; got {actual}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return data


def load_dalaj(archive: bytes) -> tuple[dict[str, list[dict]], dict[str, str]]:
    originals = {}
    positive_texts = set()
    with zipfile.ZipFile(io.BytesIO(archive)) as zipped:
        for split, expected_count in EXPECTED_COUNTS.items():
            member = f"dalaj-ged-superlim/dalaj-ged-superlim_{split}.jsonl"
            original = read_jsonl(zipped.read(member), member)
            if len(original) != expected_count:
                raise ValueError(f"{split}: expected {expected_count} rows, found {len(original)}")
            originals[split] = original
            positive_texts.update(normalized(row["sentence"]) for row in original if row["label"] == "correct")

    sources = {"Dalaj.v.2 -- SweLL gold": "dalaj_learner", "COCTAILL lesson text": "dalaj_coursebook"}
    result, direct_aliases = {}, {}
    for split, original in originals.items():
        converted = []
        for index, row in enumerate(original):
            text, label, meta = row["sentence"], row["label"], row["meta"]
            row_id = f"dalaj-{split}-{index:05d}"
            if not isinstance(text, str) or not text.strip() or label not in {"correct", "incorrect"}:
                raise ValueError(f"Invalid DaLAJ text or label at {row_id}")
            canonical = text
            span, pair = meta["error_span"], meta["confusion_pair"]
            start, stop = span["start"], span["stop"]
            if start is not None or stop is not None:
                canonical, direct = resolve_corrected_text(text, start, stop, pair["correction"], positive_texts)
                if text[start:stop] != pair["incorrect_span"]:
                    raise ValueError(f"Correction span does not match text at {row_id}")
                if canonical != direct:
                    direct_aliases[row_id] = group_id(direct)
            elif pair["incorrect_span"] is not None or pair["correction"] is not None:
                raise ValueError(f"Correction without character span at {row_id}")
            converted.append({
                "id": row_id, "text": text, "score": float(label == "correct"),
                "label": label, "group_id": group_id(canonical),
                "source": sources[meta["data_source"]], "error_type": meta.get("error_label", ""),
            })
        result["validation" if split == "dev" else split] = converted
    return result, direct_aliases


# Keep the first identical input/target; IDs and metadata are not targets.
def deduplicate(rows: list[dict]) -> tuple[list[dict], int]:
    first_by_text = {}
    for row in rows:
        first = first_by_text.setdefault(row["text"], row)
        if (row["label"], row["score"]) != (first["label"], first["score"]):
            raise ValueError("An identical input has conflicting labels within a split")
    return list(first_by_text.values()), len(rows) - len(first_by_text)


# Drop whole connected groups if any member overlaps held-out data.
def exclude_overlap(rows: list[dict], protected: set[str], families: dict[str, str]) -> tuple[list[dict], int]:
    kept, excluded_families = [], set()
    for row in rows:
        family = families[normalized(row["text"])]
        if family in protected:
            excluded_families.add(family)
        else:
            kept.append(row)
    return kept, len(excluded_families)


def load_starter(path: Path, seed: int) -> dict[str, list[dict]]:
    original = read_jsonl((path / "train.jsonl").read_bytes(), "starter/train.jsonl")
    if len(original) != EXPECTED_STARTER_COUNTS["train"]:
        raise ValueError("Expected 478 examples in the supplied starter training file")
    grouped = defaultdict(list)
    for row in original:
        grouped[str(row["group"])].append(row)
    group_keys = sorted(grouped)
    random.Random(seed).shuffle(group_keys)
    cut = int(0.8 * len(group_keys))
    training_groups = set(group_keys[:cut])
    result = {"starter_train": [], "starter_validation": []}
    for key in sorted(grouped):
        examples = grouped[key]
        good_texts = {row["text"] for row in examples if row["label"] == "good"}
        if len(good_texts) > 1:
            raise ValueError(f"Starter group {key!r} has multiple distinct good examples")
        # Keep singleton identities without inventing a correction.
        if good_texts:
            canonical_group = group_id(next(iter(good_texts)))
        else:
            canonical_group = sha256(b"starter-unpaired-group\0" + key.encode("utf-8"))
        split = "starter_train" if key in training_groups else "starter_validation"
        for row in examples:
            if row["label"] not in {"good", "poor"} or not isinstance(row["text"], str):
                raise ValueError(f"Invalid starter example in group {key!r}")
            score = float(row["score"])
            if not 0 <= score <= 1:
                raise ValueError(f"Invalid starter score in group {key!r}")
            result[split].append({
                "id": f"starter-{row['id']}",
                "text": row["text"],
                "score": score,
                "label": "correct" if row["label"] == "good" else "incorrect",
                "group_id": canonical_group,
                "source": "starter",
                "error_type": row.get("error", ""),
            })
    return result


def validate(rows: list[dict], name: str) -> None:
    ids = set()
    for row in rows:
        if set(row) != SCHEMA:
            raise ValueError(f"Unexpected schema in {name}")
        if row["id"] in ids:
            raise ValueError(f"Duplicate ID in {name}: {row['id']}")
        ids.add(row["id"])
        if not isinstance(row["text"], str) or not row["text"].strip():
            raise ValueError(f"Empty or invalid text in {name}")
        if not isinstance(row["score"], float) or not 0 <= row["score"] <= 1:
            raise ValueError(f"Invalid score in {name}")
        if row["label"] not in {"correct", "incorrect"}:
            raise ValueError(f"Invalid label in {name}")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    data = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n" for row in rows)
    path.write_bytes(data.encode("utf-8"))


def prepare(root: Path, seed: int, include_starter: bool) -> dict:
    upstream = root / "upstream" / "data"
    starter_test = read_jsonl((upstream / "test.jsonl").read_bytes(), "starter/test.jsonl")
    if len(starter_test) != EXPECTED_STARTER_COUNTS["test"]:
        raise ValueError("Expected 120 starter test inputs")
    if any(set(row) != {"id", "text"} or not isinstance(row["text"], str) for row in starter_test):
        raise ValueError("Starter test must contain only id and text")

    archive_path = root / "data" / "raw" / "dalaj-ged-superlim.zip"
    dalaj, aliases = load_dalaj(pinned_archive(archive_path))
    splits = {**dalaj, **load_starter(upstream, seed)}
    # Build families before removing any rows, so transitive links between splits survive filtering.
    all_rows = [row for rows in splits.values() for row in rows]
    families = build_family_index(all_rows + starter_test, aliases)
    reserved_test = splits["test"] + starter_test
    reserved_for_training = reserved_test + splits["validation"] + splits["starter_validation"]
    heldout = {
        "train": reserved_for_training, "starter_train": reserved_for_training,
        "validation": reserved_test, "starter_validation": reserved_test + splits["validation"],
        "test": [],
    }
    protected = {name: {families[normalized(row["text"])] for row in rows} for name, rows in heldout.items()}
    counts = {}
    for name, rows in splits.items():
        kept, excluded_families = exclude_overlap(rows, protected[name], families)
        splits[name], duplicates = deduplicate(kept)
        counts[name] = {
            "overlap_rows_removed": len(rows) - len(kept),
            "overlap_families_removed": excluded_families,
            "duplicate_rows_removed": duplicates,
        }
    if include_starter:
        splits["train"], duplicates = deduplicate(splits["train"] + splits["starter_train"])
        counts["train"]["starter_rows_added"] = len(splits["starter_train"])
        counts["train"]["duplicate_rows_removed"] += duplicates

    for name, rows in splits.items():
        validate(rows, name)
        if any(families[normalized(row["text"])] in protected[name] for row in rows):
            raise ValueError(f"{name} still contains a family shared with held-out data")

    output = root / "data" / "processed"
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        write_jsonl(output / f"{name}.jsonl", rows)
        counts[name].update(rows=len(rows), groups=len({row["group_id"] for row in rows}))
    for name in ("test.jsonl", "test_labels.jsonl"):
        if (upstream / name).is_file():
            shutil.copyfile(upstream / name, output / f"starter_{name}")

    summary = {"seed": seed, "include_starter_in_train": include_starter, "splits": counts}
    (output / "split_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1], help="Repository root (default: script parent repository)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include-starter", action="store_true", help="Add only starter_train to train; preserve separate validation sets")
    args = parser.parse_args()
    summary = prepare(args.root.resolve(), args.seed, args.include_starter)
    for name, split in summary["splits"].items():
        print(f"{name}: {split['rows']} rows, {split['overlap_rows_removed']} overlaps and "
              f"{split['duplicate_rows_removed']} duplicates removed")


if __name__ == "__main__":
    main()
