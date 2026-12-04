"""Score sentences and passages with a fine-tuned encoder."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from itertools import islice
import json
import math
import os
from pathlib import Path
import re
from typing import Any


POLICIES = ("token_windows", "whole_text", "sentence_chunks", "sentences")
SENTENCE_SPLITTER_VERSION = "sv_rules_v1"
INFERENCE_DEFAULTS = {
    "format_version": 1,
    "policy": "token_windows",
    "max_length": 256,
    "stride": 64,
    "whole_text_max_length": 1024,
    "batch_size": 16,
    "cpu_threads": 4,
    "dtype": "float32",
    "blank_text_score": 0.0,
    "activation": "sigmoid",
    "aggregation": "content_token_weighted_mean",
    "score_semantics": "uncalibrated_acceptability",
    "sentence_splitter": SENTENCE_SPLITTER_VERSION,
}


# Read versioned inference defaults; an absent file preserves the old CLI.
def load_inference_config(path: str | Path | None = None) -> dict[str, Any]:
    result = dict(INFERENCE_DEFAULTS)
    if path is not None and Path(path).is_file():
        supplied = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(supplied, dict):
            raise ValueError("Inference configuration must be a JSON object.")
        result.update(supplied)
    if result["format_version"] != 1 or result["policy"] not in POLICIES:
        raise ValueError("Unsupported inference configuration version or policy.")
    for name in ["max_length", "whole_text_max_length", "batch_size", "cpu_threads"]:
        if type(result[name]) is not int or result[name] < (4 if "length" in name else 1):
            raise ValueError(f"Inference {name} must be a positive integer of the supported size.")
    if type(result["stride"]) is not int or result["stride"] < 0:
        raise ValueError("Inference stride must be a nonnegative integer.")
    for name in ["dtype", "blank_text_score", "activation", "aggregation", "score_semantics", "sentence_splitter"]:
        if result[name] != INFERENCE_DEFAULTS[name]:
            raise ValueError(f"Unsupported inference {name}: {result[name]!r}.")
    return result


_ABBREVIATIONS = frozenset({
    "bl.a.", "d.v.s.", "dvs.", "t.ex.", "m.m.", "m.fl.", "o.s.v.", "osv.",
    "etc.", "s.k.", "p.g.a.", "fr.o.m.", "t.o.m.", "ca.", "c:a.", "jfr.",
    "obs.", "resp.", "inkl.", "exkl.", "nr.", "fig.", "kap.", "kl.",
    "dr.", "prof.", "doc.", "herr.", "fru.", "st.",
})
_SENTENCE_END = re.compile(r"[.!?]+[\"'”’»\)\]]*(?=\s|$)")
_PARAGRAPH_END = re.compile(r"\n[\t \r]*\n(?:\s*)")


# Split Swedish sentences without dropping characters.
def split_sentences(text: str) -> list[str]:
    if not text:
        return []
    boundaries = {match.end() for match in _PARAGRAPH_END.finditer(text)}
    for match in _SENTENCE_END.finditer(text):
        punctuation = match.group()
        bare = punctuation.rstrip('"\'”’») ]')
        trailing = text[match.end():]
        next_text = trailing.lstrip()
        token_match = re.search(r"[^\s]+$", text[:match.start()] + bare)
        token = token_match.group().lstrip('"\'“‘«([') if token_match else bare
        if bare == ".":
            if token.casefold() in _ABBREVIATIONS:
                continue
            if re.fullmatch(r"[A-ZÅÄÖ]\.", token) or re.fullmatch(r"\d+\.", token):
                continue
            if re.fullmatch(r"(?:[A-Za-zÅÄÖåäö]\.){2,}", token):
                continue
        # An ellipsis or a quoted exclamation may continue with an attribution.
        if next_text and next_text[0].islower() and (bare == "..." or punctuation != bare):
            continue
        # Keep separators in the preceding span; concatenating spans is lossless.
        boundary = match.end() + len(trailing) - len(next_text)
        boundaries.add(boundary)
    boundaries.add(len(text))
    parts, start = [], 0
    for end in sorted(boundaries):
        if end > start:
            parts.append(text[start:end])
            start = end
    return parts


# Use the tokenizer's native special-token processor for every unit.
def _single_encoding(tokenizer: Any, text: str) -> tuple[dict[str, list[int]], int]:
    encoded = tokenizer(
        text, truncation=False, padding=False, return_attention_mask=True,
        return_special_tokens_mask=True, return_token_type_ids=False,
    )
    return ({"input_ids": encoded["input_ids"], "attention_mask": encoded["attention_mask"]},
            sum(1 - value for value in encoded["special_tokens_mask"]))


# Pack complete adjacent sentences, retaining an overlong sentence intact.
def _sentence_chunk_texts(tokenizer: Any, text: str, max_length: int) -> Iterator[str]:
    current = ""
    for sentence in split_sentences(text):
        candidate = current + sentence
        encoded, _ = _single_encoding(tokenizer, candidate)
        if len(encoded["input_ids"]) <= max_length:
            current = candidate
            continue
        if current:
            yield current
            encoded, _ = _single_encoding(tokenizer, sentence)
        if len(encoded["input_ids"]) > max_length:
            yield sentence
            current = ""
        else:
            current = sentence
    if current:
        yield current


# Encode all text under the declared policy, with explicit fallback rules.
def tokenize_policy(
    tokenizer: Any, text: str, *, policy: str, max_length: int, stride: int,
    whole_text_max_length: int = 1024,
) -> Iterator[tuple[dict[str, list[int]], int]]:
    if policy not in POLICIES:
        raise ValueError(f"Unknown inference policy: {policy!r}.")
    if policy == "token_windows":
        yield from tokenize_windows(tokenizer, text, max_length=max_length, stride=stride)
        return
    if policy == "whole_text":
        encoded, weight = _single_encoding(tokenizer, text)
        if len(encoded["input_ids"]) <= whole_text_max_length:
            if weight:
                yield encoded, weight
            return
        policy = "sentence_chunks"
    if policy == "sentences":
        units = split_sentences(text)
    else:
        units = _sentence_chunk_texts(tokenizer, text, max_length)
    for unit in units:
        yield from tokenize_windows(tokenizer, unit, max_length=max_length, stride=stride)


# Preserve every token and count overlapping context once.
def tokenize_windows(
    tokenizer: Any, text: str, *, max_length: int, stride: int
) -> Iterator[tuple[dict[str, list[int]], int]]:
    if not tokenizer.is_fast:
        raise ValueError("A fast tokenizer is required for complete overflow windows.")
    capacity = max_length - tokenizer.num_special_tokens_to_add(pair=False)
    if capacity < 1 or not 0 <= stride < capacity:
        raise ValueError("Stride must be nonnegative and smaller than content-window capacity.")
    encoded = tokenizer(
        text,
        truncation=True,
        max_length=max_length,
        stride=stride,
        return_overflowing_tokens=True,
        return_special_tokens_mask=True,
        return_attention_mask=True,
        return_token_type_ids=False,
        padding=False,
    )
    for index, (ids, attention, special) in enumerate(
        zip(
            encoded["input_ids"],
            encoded["attention_mask"],
            encoded["special_tokens_mask"],
            strict=True,
        )
    ):
        content_length = sum(1 - value for value in special)
        if not content_length:
            continue
        weight = content_length if index == 0 else content_length - stride
        if weight <= 0 or len(ids) > max_length:
            raise ValueError("Tokenizer produced an invalid overflow window.")
        yield {"input_ids": ids, "attention_mask": attention}, weight


# Normalize a real scalar and reject invalid model output.
def validate_score(value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError("A model score must be a float, not a boolean.")
    try:
        score = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Model returned a nonnumeric score: {value!r}") from exc
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise ValueError(f"Model score must be finite and within [0, 1]; got {score!r}.")
    return score


# Load an ordinary Hugging Face one-logit classifier and score Swedish texts.
class Scorer:

    def __init__(
        self,
        model: str | Path,
        *,
        revision: str | None = None,
        device: str = "auto",
        batch_size: int = 16,
        max_length: int = 256,
        stride: int = 64,
        cpu_threads: int = 4,
        policy: str = "token_windows",
        whole_text_max_length: int = 1024,
    ) -> None:
        if batch_size < 1 or cpu_threads < 1:
            raise ValueError("Batch size and CPU thread count must be positive.")
        if max_length < 4:
            raise ValueError("Maximum length must be at least four tokens.")
        if stride < 0:
            raise ValueError("Stride must be nonnegative.")
        if policy not in POLICIES or whole_text_max_length < 4:
            raise ValueError("Unknown inference policy or invalid whole-text limit.")

        import torch
        from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = self._select_device(device)
        if self.device.type == "cpu":
            torch.set_num_threads(min(cpu_threads, os.cpu_count() or 1))
        self.batch_size = batch_size
        self.max_length = max_length
        self.stride = stride
        self.policy = policy
        self.whole_text_max_length = whole_text_max_length
        location = str(model)
        local = Path(location).is_dir()
        loading = {
            "revision": revision,
            "trust_remote_code": False,
            "local_files_only": local,
        }
        self.tokenizer = AutoTokenizer.from_pretrained(location, use_fast=True, **loading)
        config = AutoConfig.from_pretrained(location, **loading)
        if config.num_labels != 1:
            raise ValueError(f"Expected a one-logit classifier; checkpoint has {config.num_labels} labels.")
        architecture_limit = getattr(config, "max_position_embeddings", None)
        if architecture_limit is not None and max_length > architecture_limit:
            raise ValueError(
                f"Maximum length {max_length} exceeds this model's limit ({architecture_limit})."
            )
        if policy == "whole_text" and architecture_limit is not None and whole_text_max_length > architecture_limit:
            raise ValueError(
                f"Whole-text limit {whole_text_max_length} exceeds this model's limit ({architecture_limit})."
            )
        if config.model_type == "modernbert":
            config.reference_compile = False
        if self.tokenizer.pad_token_id is None:
            raise ValueError("The checkpoint tokenizer must define a padding token.")
        if not self.tokenizer.is_fast:
            raise ValueError("The checkpoint must supply a fast tokenizer for overflow windows.")
        self.special_tokens = self.tokenizer.num_special_tokens_to_add(pair=False)
        self.capacity = max_length - self.special_tokens
        if stride >= self.capacity:
            raise ValueError(
                "Stride must be smaller than maximum length minus tokenizer special tokens."
            )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            location,
            config=config,
            attn_implementation="sdpa",
            torch_dtype=torch.float32,
            **loading,
        ).to(self.device)
        self.model.eval()

    def _select_device(self, requested: str) -> Any:
        torch = self.torch
        if requested == "auto":
            if torch.cuda.is_available():
                requested = "cuda"
            elif torch.backends.mps.is_available():
                requested = "mps"
            else:
                requested = "cpu"
        selected = torch.device(requested)
        if selected.type not in {"cpu", "cuda", "mps"}:
            raise ValueError("Device must be auto, cpu, mps, cuda, or cuda:<index>.")
        if selected.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is not available.")
        if selected.type == "mps" and not torch.backends.mps.is_available():
            raise ValueError("MPS was requested but is not available.")
        return selected

    def _window_scores(self, features: list[dict[str, list[int]]]) -> list[float]:
        batch = self.tokenizer.pad(features, padding=True, return_tensors="pt")
        # Neither model requires token_type_ids for these single-sequence inputs.
        batch = {name: value.to(self.device) for name, value in batch.items()}
        with self.torch.inference_mode():
            logits = self.model(**batch).logits
            if logits.ndim != 2 or logits.shape != (len(features), 1):
                raise ValueError(f"Unexpected model output shape: {tuple(logits.shape)}.")
            scores = self.torch.sigmoid(logits[:, 0]).float().cpu().tolist()
        return [validate_score(value) for value in scores]

    def _score_documents(self, texts: Sequence[str]) -> list[float]:
        totals = [0.0] * len(texts)
        weights = [0] * len(texts)
        features: list[dict[str, list[int]]] = []
        owners: list[tuple[int, int]] = []

        def flush() -> None:
            if not features:
                return
            for (owner, weight), score in zip(owners, self._window_scores(features), strict=True):
                totals[owner] += weight * score
                weights[owner] += weight
            features.clear()
            owners.clear()

        for index, text in enumerate(texts):
            if not isinstance(text, str):
                raise ValueError(f"Text at batch position {index} must be a string.")
            if not text.strip():
                continue
            for encoded, weight in tokenize_policy(
                self.tokenizer, text, policy=self.policy, max_length=self.max_length,
                stride=self.stride, whole_text_max_length=self.whole_text_max_length,
            ):
                features.append(encoded)
                owners.append((index, weight))
                if len(features) == self.batch_size:
                    flush()
        flush()
        return [
            validate_score(total / weight) if weight else 0.0
            for total, weight in zip(totals, weights, strict=True)
        ]

    # Yield scores in input order, buffering at most ``batch_size`` documents.
    def iter_scores(self, texts: Iterable[str]) -> Iterator[float]:
        stream = iter(texts)
        while batch := list(islice(stream, self.batch_size)):
            yield from self._score_documents(batch)

    # Return ordered scores; use ``iter_scores`` for unbounded corpora.
    def score(self, texts: Iterable[str]) -> list[float]:
        return list(self.iter_scores(texts))
