#!/usr/bin/env python3
"""Score Swedish text through the assignment JSONL interface."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from itertools import islice
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import Any, Protocol

from src.scoring import POLICIES, Scorer, load_inference_config, validate_score


REPO_ROOT = Path(__file__).resolve().parent


class BatchScorer(Protocol):
    def score(self, texts: Sequence[str]) -> Sequence[float]: ...


def _reject_constant(value: str) -> None:
    raise ValueError(f"Nonstandard JSON numeric constant {value!r}.")


# Parse a strict JSON record and include its source line in any error.
def parse_record(line: str, line_number: int) -> dict[str, Any]:
    try:
        record = json.loads(line, parse_constant=_reject_constant)
        if not isinstance(record, dict):
            raise ValueError("Expected a JSON object.")
        if "id" not in record:
            raise ValueError("Missing required 'id' field.")
        if "text" not in record or not isinstance(record["text"], str):
            raise ValueError("The required 'text' field must be a string.")
        # Reject overflowed floats (e.g. 1e400), including inside structured IDs.
        json.dumps(record["id"], ensure_ascii=False, allow_nan=False)
        return {"id": record["id"], "text": record["text"]}
    except (ValueError, TypeError, OverflowError, RecursionError) as exc:
        raise ValueError(f"Input line {line_number}: {exc}") from exc


# Write one score per record and replace the output only after success.
def score_jsonl(
    input_path: str | Path,
    output_path: str | Path,
    scorer_factory: Callable[[], BatchScorer],
    *,
    record_batch_size: int = 64,
) -> int:
    if record_batch_size < 1:
        raise ValueError("Record batch size must be positive.")
    source = Path(input_path).expanduser()
    destination = Path(output_path).expanduser()
    if source.resolve() == destination.resolve() or (
        source.exists() and destination.exists() and os.path.samefile(source, destination)
    ):
        raise ValueError("Input and output paths must refer to different files.")
    if not source.is_file():
        raise ValueError(f"Input file does not exist or is not a regular file: {source}")
    if not destination.parent.is_dir():
        raise ValueError(f"Output directory does not exist: {destination.parent}")

    temporary_path: Path | None = None
    scorer: BatchScorer | None = None
    count = 0
    try:
        with source.open("r", encoding="utf-8") as stream, tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as target:
            temporary_path = Path(target.name)
            records = (
                parse_record(line, number)
                for number, line in enumerate(stream, start=1) if line.strip()
            )
            while pending := list(islice(records, record_batch_size)):
                # Explicitly exclude blank texts from model inference.
                active = [i for i, record in enumerate(pending) if record["text"].strip()]
                scores = [0.0] * len(pending)
                if active:
                    if scorer is None:
                        scorer = scorer_factory()
                    predicted = list(scorer.score([pending[i]["text"] for i in active]))
                    if len(predicted) != len(active):
                        raise ValueError(
                            f"Model returned {len(predicted)} scores for {len(active)} texts."
                        )
                    for index, score in zip(active, predicted, strict=True):
                        scores[index] = validate_score(score)
                for record, score in zip(pending, scores, strict=True):
                    target.write(
                        json.dumps(
                            {"id": record["id"], "score": score},
                            ensure_ascii=False,
                            allow_nan=False,
                        )
                        + "\n"
                    )
                count += len(pending)
            target.flush()
            os.fsync(target.fileno())
        os.replace(temporary_path, destination)
        temporary_path = None
        return count
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


# Resolve an explicit model, local final checkpoint, or published model ID.
def resolve_model(
    supplied: str | None, *, repo_root: Path = REPO_ROOT
) -> tuple[str, str | None]:
    if supplied:
        path = Path(supplied).expanduser()
        return (str(path.resolve()), None) if path.is_dir() else (supplied, None)
    local = repo_root / "models" / "final"
    if local.is_dir():
        return str(local), None
    metadata = repo_root / "configs" / "submission.json"
    if metadata.is_file():
        try:
            details = json.loads(metadata.read_text(encoding="utf-8"))
        except (ValueError, OSError) as exc:
            raise ValueError(f"Cannot read model publication configuration: {metadata}") from exc
        if not isinstance(details, dict):
            raise ValueError(f"Model publication configuration must be a JSON object: {metadata}")
        model_id = details.get("model_id")
        revision = details.get("revision")
        if isinstance(model_id, str) and re.fullmatch(r"[\w.-]+/[\w.-]+", model_id):
            if revision is not None and not isinstance(revision, str):
                raise ValueError("Model revision in configs/submission.json must be a string or null.")
            return model_id, revision
    raise ValueError(
        "No local models/final checkpoint or published model ID is configured. "
        "Pass --model PATH_OR_HF_ID, or set model_id in configs/submission.json "
        "after publishing the prepared model."
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Input UTF-8 JSONL file.")
    parser.add_argument("--output", required=True, type=Path, help="Output UTF-8 JSONL file.")
    parser.add_argument("--model", help="Local model directory or Hugging Face model ID.")
    parser.add_argument("--inference-config", type=Path, help="JSON scoring settings; defaults to configs/inference.json beside this script.")
    parser.add_argument("--device", default=os.environ.get("GRAMMAR_DEVICE", "auto"), help="auto, cpu, mps, cuda, or cuda:<index>; defaults to GRAMMAR_DEVICE or auto.")
    parser.add_argument("--policy", choices=POLICIES, help="Override the saved inference policy.")
    parser.add_argument("--batch-size", type=int, help="Maximum scoring units per model batch.")
    parser.add_argument("--max-length", type=int, help="Tokens per window/chunk, including special tokens.")
    parser.add_argument("--stride", type=int, help="Context tokens repeated only in overflow windows.")
    parser.add_argument("--whole-text-max-length", type=int, help="Whole-text policy limit; longer inputs use sentence chunks.")
    parser.add_argument("--cpu-threads", type=int, default=os.environ.get("GRAMMAR_CPU_THREADS"), help="Maximum CPU compute threads; CLI/GRAMMAR_CPU_THREADS overrides the saved setting.")
    args = parser.parse_args(argv)
    config_path = args.inference_config or REPO_ROOT / "configs/inference.json"
    if args.inference_config is not None and not config_path.is_file():
        parser.error(f"Explicit inference configuration does not exist: {config_path}")
    try:
        settings = load_inference_config(config_path)
        for name in ["policy", "batch_size", "max_length", "stride", "cpu_threads", "whole_text_max_length"]:
            value = getattr(args, name)
            if value is not None:
                settings[name] = value
        if (settings["batch_size"] < 1 or settings["cpu_threads"] < 1 or settings["max_length"] < 4
                or settings["whole_text_max_length"] < 4 or settings["stride"] < 0):
            raise ValueError("Batch size/threads must be positive, lengths at least 4, and stride nonnegative.")
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))

    def create_scorer() -> Scorer:
        model, revision = resolve_model(args.model, repo_root=REPO_ROOT)
        return Scorer(
            model,
            revision=revision,
            device=args.device,
            batch_size=settings["batch_size"],
            max_length=settings["max_length"],
            stride=settings["stride"],
            cpu_threads=settings["cpu_threads"],
            policy=settings["policy"],
            whole_text_max_length=settings["whole_text_max_length"],
        )

    try:
        count = score_jsonl(args.input, args.output, create_scorer)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"Prediction failed: {exc}", file=sys.stderr)
        return 1
    print(f"Scored {count} records -> {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
