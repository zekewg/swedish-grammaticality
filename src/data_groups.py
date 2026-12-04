"""Resolve correction families and text aliases."""
from __future__ import annotations

import re
import unicodedata


def normalized(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip().casefold()


# Match correction boundaries to a unique source-positive sentence.
def resolve_corrected_text(
    text: str,
    start: int,
    stop: int,
    correction: str,
    positive_texts: set[str],
) -> tuple[str, str]:
    """Return the corrected identity and its direct reconstruction for family matching."""
    if not isinstance(start, int) or not isinstance(stop, int) or not 0 <= start <= stop <= len(text):
        raise ValueError("Invalid correction character span")
    if not isinstance(correction, str):
        raise ValueError("Correction must be text")
    left, right = text[:start], text[stop:]
    direct = left + correction + right
    candidates = {
        normalized(left + left_space + correction + right_space + right)
        for left_space in ("", " ")
        for right_space in ("", " ")
    }
    matches = candidates & positive_texts
    direct = normalized(direct)
    canonical = next(iter(matches)) if len(matches) == 1 else direct
    return canonical, direct


# Connect text and correction aliases before filtering splits.
def build_family_index(rows: list[dict],
                       group_aliases: dict[str, str] | None = None) -> dict[str, str]:
    parent: dict[str, str] = {}

    def find(value: str) -> str:
        parent.setdefault(value, value)
        root = value
        while parent[root] != root:
            root = parent[root]
        while parent[value] != value:
            previous = parent[value]
            parent[value] = root
            value = previous
        return root

    def union(left: str, right: str) -> None:
        a, b = find(left), find(right)
        if a != b:
            # Lexical roots make the identity independent of row iteration.
            small, large = sorted((a, b))
            parent[large] = small

    texts = set()
    for row in rows:
        text = normalized(row["text"])
        texts.add(text)
        raw_key = "text:" + text
        find(raw_key)
        if "group_id" in row:
            union(raw_key, "group:" + row["group_id"])
        if group_aliases and isinstance(row.get("id"), str) and row["id"] in group_aliases:
            union(raw_key, "group:" + group_aliases[row["id"]])
    return {text: find("text:" + text) for text in sorted(texts)}
