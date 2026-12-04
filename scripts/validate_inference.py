"""Compare passage-scoring policies on controlled Swedish edits."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from predict import resolve_model
from scripts.evaluate_final import evaluate_metrics, read_jsonl
from src.scoring import POLICIES, Scorer, load_inference_config

EDIT = re.compile(r"\[([^|\[\]]+)\|([^|\[\]]+)\|([^|\[\]]+)\]")


@dataclass
class Passage:
    group_id: str
    sentence_count: int
    texts: dict[str, str]
    comparisons: list[tuple[str, str]]


def make_passage(group_id: str, lines: list[str]) -> Passage:
    """Expand the annotated sentences into clean and progressively edited passages."""
    sentences = []
    for line in lines:
        edits = list(EDIT.finditer(line))
        if len(edits) != 1:
            raise ValueError(f"Expected one [original|replacement|error type] in {line!r}")
        edit = edits[0]
        prefix, suffix = line[:edit.start()], line[edit.end():]
        sentences.append((prefix + edit[1] + suffix, prefix + edit[2] + suffix))

    n = len(sentences)
    if n < 3:
        raise ValueError(f"{group_id} needs at least three sentences for the position comparisons.")

    # Add errors farthest from existing ones. Ties go to the earliest position.
    spread = [0]
    while len(spread) < n:
        remaining = [i for i in range(n) if i not in spread]
        spread.append(max(remaining, key=lambda i: min(abs(i - j) for j in spread)))

    variants = {
        "clean": (), "error_first": (0,), "error_middle": ((n - 1) // 2,), "error_last": (n - 1,),
        "errors_25pct": tuple(sorted(spread[:math.ceil(n / 4)])),
        "errors_50pct": tuple(sorted(spread[:math.ceil(n / 2)])), "errors_all": tuple(range(n)),
    }
    # On short passages, one error can already be 25%. Score that variant only once.
    texts = {}
    by_positions = {}
    aliases = {}
    for name, positions in variants.items():
        if positions not in by_positions:
            by_positions[positions] = name
            texts[name] = " ".join(bad if i in positions else good for i, (good, bad) in enumerate(sentences))
        aliases[name] = by_positions[positions]

    ladder = [aliases[key] for key in ("clean", "error_first", "errors_25pct", "errors_50pct", "errors_all")]
    ladder = list(dict.fromkeys(ladder))
    comparisons = list(zip(ladder, ladder[1:]))
    comparisons.extend([("clean", "error_middle"), ("clean", "error_last")])
    return Passage(group_id, n, texts, comparisons)


def load_passages(path: Path) -> list[Passage]:
    passages = []
    for block in path.read_text(encoding="utf-8").strip().split("\n\n"):
        header, *sentences = block.splitlines()
        topic_id, _ = header.removeprefix("# ").split(" | ", 1)
        passages.append(make_passage("svdiag_v1_" + topic_id, sentences))
    return passages


def order_summary(gaps, tolerance):
    wins = sum(gap > tolerance for gap in gaps)
    losses = sum(gap < -tolerance for gap in gaps)
    return {"n": len(gaps), "strict_improvements": wins, "ties": len(gaps) - wins - losses,
            "violations": losses, "strict_accuracy": wins / len(gaps),
            "weak_order_compliance": 1 - losses / len(gaps)}


def describe(values):
    return {"n": len(values), "mean": statistics.fmean(values), "median": statistics.median(values),
            "min": min(values), "max": max(values)}


def diagnostic_metrics(passages, scores, tolerance):
    core_gaps = []
    comparison_gaps = []
    clean_scores = []
    lengths = []
    for passage in passages:
        values = scores[passage.group_id]
        clean_scores.append(values["clean"])
        core_gaps.append(values["clean"] - values["errors_all"])
        comparison_gaps.extend(values[better] - values[worse] for better, worse in passage.comparisons)
        lengths.append(passage.sentence_count)

    by_length = {}
    for n in sorted(set(lengths)):
        gaps = [gap for gap, length in zip(core_gaps, lengths) if length == n]
        clean = [score for score, length in zip(clean_scores, lengths) if length == n]
        by_length[str(n)] = {"groups": len(clean), "clean_scores": describe(clean),
                             "clean_minus_all_corrupt": describe(gaps), "core_order": order_summary(gaps, tolerance),
                             "clean_false_rejections_at_0_5": sum(s < 0.5 for s in clean)}

    rejections = sum(s < 0.5 for s in clean_scores)
    return {"base_groups": len(passages), "variants": sum(len(p.texts) for p in passages),
            "tie_tolerance": tolerance, "primary_clean_vs_all_corrupt": order_summary(core_gaps, tolerance),
            "clean_minus_all_corrupt": describe(core_gaps), "partial_orders": order_summary(comparison_gaps, tolerance),
            "clean_scores": describe(clean_scores), "clean_false_rejections_at_0_5": rejections,
            "clean_false_rejection_rate_at_0_5": rejections / len(passages), "by_sentence_count": by_length}


def validation_metrics(rows, predictions):
    by_source = {}
    for source in sorted({row["source"] for row in rows}):
        indices = [i for i, row in enumerate(rows) if row["source"] == source]
        by_source[source] = evaluate_metrics([rows[i] for i in indices], [predictions[i] for i in indices])
    return {"overall": evaluate_metrics(rows, predictions), "by_source": by_source}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["development", "heldout_challenge"], default="development")
    parser.add_argument("--model", help="Checkpoint directory or Hub ID. Defaults to the submission model.")
    parser.add_argument("--policies", nargs="+", choices=POLICIES)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--corpus-root", type=Path, default=ROOT / "diagnostics/svdiag_v1")
    parser.add_argument("--output-dir", type=Path, help="Optionally save scores and metrics in a new summary.json.")
    parser.add_argument("--include-validation", action="store_true", help="Also score the DaLAJ and starter validation splits.")
    parser.add_argument("--processed-data-root", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--inference-config", type=Path, default=ROOT / "configs/inference.json")
    parser.add_argument("--tie-tolerance", type=float, default=1e-6)
    for option in ("max-length", "stride", "whole-text-max-length", "batch-size", "cpu-threads"):
        parser.add_argument("--" + option, type=int)
    args = parser.parse_args()
    if not math.isfinite(args.tie_tolerance) or not 0 <= args.tie_tolerance < 1:
        parser.error("--tie-tolerance must be in [0, 1).")

    output = args.output_dir / "summary.json" if args.output_dir else None
    if output and output.exists():
        parser.error(f"{output} already exists. Choose a different output directory.")
    config = load_inference_config(args.inference_config)
    keys = ("max_length", "stride", "whole_text_max_length", "batch_size", "cpu_threads")
    settings = {k: config[k] if getattr(args, k) is None else getattr(args, k) for k in keys}
    model, revision = resolve_model(args.model)
    policies = args.policies or (POLICIES if args.split == "development" else [config["policy"]])
    passages = load_passages(args.corpus_root / f"{args.split}_source.txt")
    validation = {}
    if args.include_validation:
        for name, filename in [("dalaj_validation", "validation.jsonl"), ("starter_validation", "starter_validation.jsonl")]:
            validation[name] = read_jsonl(args.processed_data_root / filename)

    variants = [(p.group_id, name, text) for p in passages for name, text in p.texts.items()]
    summary = {"split": args.split, "selected_policy": config["policy"], "policies": {}}
    for policy in policies:
        scorer = Scorer(model, revision=revision, policy=policy, device=args.device, **settings)
        start = time.perf_counter()
        predictions = scorer.score(text for _, _, text in variants)
        seconds = time.perf_counter() - start
        scores = {p.group_id: {} for p in passages}
        for (group_id, name, _), score in zip(variants, predictions, strict=True):
            scores[group_id][name] = score
        metrics = diagnostic_metrics(passages, scores, args.tie_tolerance)
        result = {"diagnostics": metrics, "prediction_seconds": seconds, "scores": scores, "validation": {}}
        for name, rows in validation.items():
            result["validation"][name] = validation_metrics(rows, scorer.score(row["text"] for row in rows))
        summary["policies"][policy] = result
        orders = metrics["partial_orders"]
        print(f"{policy}: {orders['strict_improvements']}/{orders['n']} expected orders, "
              f"{orders['ties']} ties, {orders['violations']} reversals")
        if validation:
            for name, metrics in result["validation"].items():
                auc = metrics["overall"]["roc_auc"]
                if auc is not None:
                    print(f"  {name} AUC {auc:.3f}")
        del scorer

    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as stream:
            json.dump(summary, stream, indent=2, allow_nan=False)
            stream.write("\n")


if __name__ == "__main__":
    main()
