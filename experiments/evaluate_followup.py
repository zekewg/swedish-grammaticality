"""Evaluate candidate checkpoints, compare paired predictions, or benchmark the prediction CLI."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import combinations
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import time

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import balanced_accuracy_score, mean_absolute_error, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.evaluate_final import checked_predictions, read_jsonl

RESULTS = ROOT / "experiments/results"
CONFIG = ROOT / "configs/inference.json"
BOOTSTRAP_SEED = 20261124


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def ordered_input_sha(rows):
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def id_key(value):
    """Preserve the JSON type so that e.g. 1 and "1" remain distinct."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def binary_labels(rows):
    if any(row["label"] not in {"correct", "incorrect"} for row in rows):
        raise ValueError("Unexpected binary label")
    return np.asarray([row["label"] == "correct" for row in rows], dtype=bool)


def family_ids_available(rows):
    return all(row.get("family_grouping_available", True) and row.get("group_id") is not None for row in rows)


def rho(targets, predictions):
    if len(targets) < 3 or len(set(targets)) < 2 or len(set(predictions)) < 2:
        return None
    return float(spearmanr(targets, predictions).statistic)


def metrics(rows, predictions, *, ordinal=False):
    predictions = checked_predictions(rows, predictions)
    targets = np.asarray([row["score"] for row in rows], dtype=float)
    if not np.isfinite(targets).all():
        raise ValueError("Targets must be finite")
    grouped = family_ids_available(rows)
    result = {"n": len(rows), "spearman": rho(targets, predictions), "family_grouping_available": grouped,
              "families": len({id_key(row["group_id"]) for row in rows}) if grouped else None}
    if ordinal:
        return result
    if ((targets < 0) | (targets > 1)).any():
        raise ValueError("Nonordinal targets must be within [0,1]")
    labels = binary_labels(rows)
    both_classes = len(set(labels)) == 2
    result.update(roc_auc=float(roc_auc_score(labels, predictions)) if both_classes else None,
                  balanced_accuracy_at_0_5=float(balanced_accuracy_score(labels, predictions >= .5)) if both_classes else None,
                  mae=float(mean_absolute_error(targets, predictions)) if rows else None,
                  positives=int(labels.sum()), negatives=int((~labels).sum()))
    return result


def ordering(rows, predictions):
    if not family_ids_available(rows):
        return {"available": False, "reason": "Source-family identifiers were not supplied; no family ordering was computed."}
    groups = defaultdict(list)
    for row, prediction in zip(rows, predictions, strict=True):
        groups[id_key(row["group_id"])].append((row, prediction))
    wins = ties = losses = 0
    family_accuracy, location_gaps = [], []
    for members in groups.values():
        outcomes = Counter()
        for (left, left_score), (right, right_score) in combinations(members, 2):
            if left["score"] == right["score"]:
                continue
            delta = left_score - right_score if left["score"] > right["score"] else right_score - left_score
            outcome = "win" if delta > 1e-6 else "loss" if delta < -1e-6 else "tie"
            outcomes[outcome] += 1
        if outcomes:
            family_accuracy.append((outcomes["win"] + .5 * outcomes["tie"]) / outcomes.total())
        wins += outcomes["win"]
        ties += outcomes["tie"]
        losses += outcomes["loss"]
        one_error = [score for row, score in members if row.get("error_count") == 1]
        if len(one_error) == 2:
            location_gaps.append(abs(one_error[0] - one_error[1]))
    total = wins + ties + losses
    return {"available": True, "strict_wins": wins, "ties_1e_6": ties, "reversals": losses, "comparisons": total,
            "definition": "All unequal-target pairs within each supplied source family; not the historical DaLAJ negative-versus-mean-positive statistic.",
            "pooled_half_tie_accuracy": (wins + .5 * ties) / total if total else None,
            "macro_family_accuracy": float(np.mean(family_accuracy)) if family_accuracy else None,
            "informative_families": len(family_accuracy),
            "mean_absolute_one_error_location_gap": float(np.mean(location_gaps)) if location_gaps else None}


def datasets(include_public=False):
    prepared = ROOT / "data/processed"
    fresh = []
    for family in read_jsonl(ROOT / "experiments/data/fresh_panel.jsonl"):
        metadata = {k: v for k, v in family.items() if k != "variants"}
        for variant in family["variants"]:
            row = {**metadata, **variant, "id": family["family_id"] + ":" + variant["variant_id"],
                   "group_id": family["family_id"], "score": variant["expected_rank"],
                   "family_metadata": metadata, "variant_metadata": variant}
            for flag, default in (("cross_sentence", False), ("core", True)):
                row.setdefault(flag, default)
                if type(row[flag]) is not bool:
                    raise ValueError(f"Invalid diagnostic flag: {flag}")
            fresh.append(row)
    result = {"starter_validation": read_jsonl(prepared / "starter_validation.jsonl"),
              "dalaj_validation": read_jsonl(prepared / "validation.jsonl"), "fresh_ai_panel": fresh}
    if include_public:
        result["dalaj_public_test"] = read_jsonl(prepared / "test.jsonl")
        inputs = read_jsonl(prepared / "starter_test.jsonl")
        labels = read_jsonl(prepared / "starter_test_labels.jsonl")
        gold = {id_key(row["id"]): row for row in labels}
        input_ids = {id_key(row["id"]) for row in inputs}
        if len(gold) != len(labels) or len(input_ids) != len(inputs) or input_ids != set(gold):
            raise ValueError("Public starter input and label IDs must be unique and match")
        public_rows = []
        for row in inputs:
            target = gold[id_key(row["id"])]
            public = {**row, **target, "original_label": target["label"],
                      "label": {"good": "correct", "poor": "incorrect"}[target["label"]],
                      "family_grouping_available": False,
                      "family_grouping_note": "The supplied public starter files do not provide verified source-family grouping."}
            public.pop("group_id", None)
            public_rows.append(public)
        result["starter_public_test"] = public_rows
    return result


def subset_indices(name, rows):
    if name.startswith("starter"):
        return {"flawed": [i for i, row in enumerate(rows) if row["label"] == "incorrect"]}
    if name.startswith("dalaj"):
        return {source: [i for i, row in enumerate(rows) if row["source"] == "dalaj_" + source]
                for source in ("learner", "coursebook")}
    selectors = {
        "sentence": lambda row: row["kind"] == "sentence",
        "paragraph": lambda row: row["kind"] == "paragraph",
        "core": lambda row: row["core"],
        "core_unconfounded": lambda row: row["core"] and not row["cross_sentence"],
        "cross_sentence_qualified": lambda row: row["cross_sentence"],
        "supplementary": lambda row: not row["core"],
        "paragraph_core_unconfounded": lambda row: row["kind"] == "paragraph" and row["core"] and not row["cross_sentence"],
    }
    subsets = {"flawed": [i for i, row in enumerate(rows) if row["error_count"] > 0]}
    for label, select in selectors.items():
        subsets[label] = [i for i, row in enumerate(rows) if select(row)]
        subsets[label + "_flawed"] = [i for i in subsets[label] if rows[i]["error_count"] > 0]
    return subsets


def sections(name, rows, predictions):
    ordinal = name == "fresh_ai_panel"
    report = {"all": metrics(rows, predictions, ordinal=ordinal),
              "unequal_grade_pair_ordering": ordering(rows, predictions)}
    if name.startswith("dalaj"):
        negative = defaultdict(list)
        for row, score in zip(rows, predictions, strict=True):
            if row["label"] == "incorrect":
                negative[str(row.get("error_type"))].append(score >= .5)
        report["negative_error_types"] = {
            code: {"n": len(values), "false_acceptances_at_0_5": int(sum(values)),
                   "false_acceptance_rate_at_0_5": float(np.mean(values))}
            for code, values in sorted(negative.items())}
    if ordinal:
        report["interpretation"] = {
            "labels": "AI-assigned ordinal categories, not human severity grades; flawed means injected error_count > 0.",
            "all": "Includes cross-sentence pronoun probes and supplementary concentrated-error variants.",
            "core_unconfounded": "Core variants excluding linguistically qualified cross-sentence pronoun probes; no claim of general independence.",
            "cross_sentence_qualified": "Intended antecedent agreement may allow inferred/situational readings; interpret these probes separately.",
            "supplementary": "Extra concentrated-error variants; equal error count does not establish equal human severity."}
        report["variant_type_counts"] = dict(Counter(row["variant_type"] for row in rows))
    for subset, indices in subset_indices(name, rows).items():
        texts = [rows[i] for i in indices]
        scores = [predictions[i] for i in indices]
        report[subset] = {"metrics": metrics(texts, scores, ordinal=ordinal), "unequal_grade_pair_ordering": ordering(texts, scores)}
    return report


def predict(args):
    from src.scoring import Scorer, load_inference_config

    model = ROOT / args.model
    out = args.output if args.output else RESULTS / args.name
    if (args.output and out.exists()) or (out / "validation_summary.json").exists():
        raise SystemExit(f"Choose a fresh output directory: {out}")
    cfg = load_inference_config(CONFIG)
    settings = {k: cfg[k] for k in ("batch_size", "cpu_threads", "policy", "max_length", "stride", "whole_text_max_length")}
    start = time.perf_counter()
    scorer = Scorer(model, device=args.device, **settings)
    loaded = time.perf_counter() - start
    out.mkdir(parents=True, exist_ok=args.output is None)
    results, input_hashes = {}, {}
    for name, rows in datasets(args.include_public).items():
        started = time.perf_counter()
        scores = checked_predictions(rows, scorer.score([row["text"] for row in rows])).tolist()
        seconds = time.perf_counter() - started
        path = out / (name + "_predictions.jsonl")
        with path.open("w", encoding="utf-8") as stream:
            for row, score in zip(rows, scores, strict=True):
                stream.write(json.dumps({"id": row["id"], "score": score}, ensure_ascii=False) + "\n")
        results[name] = sections(name, rows, scores)
        results[name]["prediction_seconds"] = seconds
        input_hashes[name] = ordered_input_sha(rows)
    report = {"candidate": args.name, "model": os.path.relpath(model, ROOT), "scoring_policy": settings,
              "actual_device": str(scorer.device), "datasets": results, "input_hashes": input_hashes,
              "parameters": sum(p.numel() for p in scorer.model.parameters()), "model_load_seconds": loaded,
              "total_inprocess_seconds": time.perf_counter() - start}
    write(out / "validation_summary.json", report)
    print(f"Scored {len(results)} datasets for {args.name}. Results: {out}")


def bootstrap(rows, control, candidate, metric, repeats=2000):
    """Resample whole families, using the same draw for both models."""
    if metric not in {"spearman", "auc"} or type(repeats) is not int or repeats < 1:
        raise ValueError("Expected spearman or auc, and a positive replicate count")
    if not family_ids_available(rows):
        raise ValueError("Family bootstrap requires verified source-family IDs")
    members = defaultdict(list)
    for i, row in enumerate(rows):
        members[id_key(row["group_id"])].append(i)
    groups = list(members.values())
    result = {"metric": metric, "n": len(rows), "families": len(groups), "candidate_minus_control": None,
              "paired_family_bootstrap_95pct": [None, None], "replicates_requested": repeats,
              "replicates_valid": 0, "seed": BOOTSTRAP_SEED}
    if not rows:
        return {**result, "reason": "Empty subset"}
    targets = np.array([row["score"] for row in rows], dtype=float) if metric == "spearman" else binary_labels(rows)
    if not np.isfinite(targets).all():
        raise ValueError("Bootstrap targets must be finite")
    control = checked_predictions(rows, control)
    candidate = checked_predictions(rows, candidate)
    score = rho if metric == "spearman" else roc_auc_score

    def difference(indices):
        labels = targets[indices]
        if len(set(labels)) < 2:
            return None
        before = score(labels, control[indices])
        after = score(labels, candidate[indices])
        return float(after - before) if before is not None and after is not None else None

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    values = []
    for _ in range(repeats):
        sample = rng.integers(0, len(groups), len(groups))
        delta = difference(np.concatenate([groups[i] for i in sample]))
        if delta is not None and math.isfinite(delta):
            values.append(delta)
    result["candidate_minus_control"] = difference(np.arange(len(rows)))
    result["replicates_valid"] = len(values)
    if values:
        result["paired_family_bootstrap_95pct"] = np.quantile(values, [.025, .975]).tolist()
    return result


def load_candidate(name, data):
    out = RESULTS / name
    summary = json.loads((out / "validation_summary.json").read_text(encoding="utf-8"))
    if summary["candidate"] != name:
        raise ValueError(f"Unexpected candidate in {out}")
    predictions = {}
    for dataset, rows in data.items():
        # Include targets and group IDs: reusing row IDs alone would miss edits to the split.
        if "input_hashes" in summary:
            recorded = summary["input_hashes"][dataset]
        else:
            recorded = summary["input_provenance"][dataset]["ordered_input_sha256"]
        if recorded != ordered_input_sha(rows):
            raise ValueError(f"Evaluation data changed: {name}/{dataset}")
        path = out / (dataset + "_predictions.jsonl")
        saved = read_jsonl(path)
        if [id_key(row["id"]) for row in saved] != [id_key(row["id"]) for row in rows]:
            raise ValueError(f"Prediction IDs/order differ: {name}/{dataset}")
        predictions[dataset] = checked_predictions(rows, [row["score"] for row in saved]).tolist()
    return summary, predictions


def compare(args):
    data = datasets()
    summaries, predictions = {}, {}
    for name in args.names:
        summaries[name], predictions[name] = load_candidate(name, data)
    if len({report["actual_device"] for report in summaries.values()}) != 1:
        raise ValueError("Compare checkpoints scored on the same device")

    policies = {json.dumps(s.get("scoring_policy", s.get("inference_config_sha256")), sort_keys=True)
                for s in summaries.values()}
    if len(policies) != 1:
        raise ValueError("Compare checkpoints scored with the same inference settings")

    pairs = [("control_base", "frozen_base"), ("control_base", "large_full"), ("control_base", "aug_bce"),
             ("aug_bce", "aug_pair"), ("incumbent", "control_base"), ("incumbent", "aug_bce"), ("incumbent", "aug_pair")]
    endpoints = {"starter_validation": ("flawed", "all"), "dalaj_validation": ("learner",),
                 "fresh_ai_panel": ("all", "flawed", "core_unconfounded", "core_unconfounded_flawed",
                                    "sentence_flawed", "paragraph_core_unconfounded_flawed")}
    comparisons = {}
    for control, candidate in pairs:
        if control not in predictions or candidate not in predictions:
            continue
        values = {}
        for dataset, subsets in endpoints.items():
            rows = data[dataset]
            indices = {"all": range(len(rows)), **subset_indices(dataset, rows)}
            metric = "auc" if dataset == "dalaj_validation" else "spearman"
            for subset in subsets:
                ix = indices[subset]
                estimate = bootstrap([rows[i] for i in ix], [predictions[control][dataset][i] for i in ix],
                                     [predictions[candidate][dataset][i] for i in ix], metric, args.replicates)
                if dataset == "fresh_ai_panel":
                    estimate["evidence_status"] = "AI diagnostic only: expected ordinal ranks are not independently graded human severity."
                values[f"{dataset}:{subset}"] = estimate
        comparisons[f"{candidate} minus {control}"] = values
    write(RESULTS / "comparison.json", {"comparisons": comparisons})
    print(f"Saved {len(comparisons)} paired comparisons to {RESULTS / 'comparison.json'}")


def benchmark(args):
    if args.repeats < 1:
        raise ValueError("Benchmark repeats must be positive")
    out = RESULTS / "timing"
    out.mkdir(parents=True, exist_ok=True)
    input_file = ROOT / "data/processed/starter_validation.jsonl"
    rows = read_jsonl(input_file)
    runs = []
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    for repetition in range(args.repeats):
        for name in args.names:
            model = ROOT / "models" / ("final" if name == "incumbent" else name)
            destination = out / f"{name}-{repetition}.jsonl"
            command = [sys.executable, str(ROOT / "predict.py"), "--input", str(input_file), "--output", str(destination),
                       "--model", str(model), "--device", "cpu"]
            start = time.perf_counter()
            with destination.with_suffix(".log").open("w", encoding="utf-8") as log:
                subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            elapsed = time.perf_counter() - start
            saved = read_jsonl(destination)
            if [id_key(row["id"]) for row in saved] != [id_key(row["id"]) for row in rows]:
                raise ValueError(f"Benchmark output IDs/order differ: {name}")
            checked_predictions(rows, [row["score"] for row in saved])
            runs.append({"candidate": name, "repetition": repetition, "seconds": elapsed,
                         "texts_per_minute": len(rows) * 60 / elapsed})
    summary = {}
    for name in args.names:
        seconds = [run["seconds"] for run in runs if run["candidate"] == name]
        middle = median(seconds)
        summary[name] = {"median_seconds": middle, "median_texts_per_minute": len(rows) * 60 / middle, "seconds": seconds}
    write(out / "summary.json", {"input": str(input_file.relative_to(ROOT)),
          "n": len(rows), "repeats": args.repeats, "runs": runs, "summary": summary,
          "scope": "Fresh CPU subprocess; cached loading/startup/tokenization/inference/output included; sequential round-robin; ordinary background activity not eliminated."})
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(required=True)
    predict_parser = actions.add_parser("predict")
    predict_parser.add_argument("--name", required=True)
    predict_parser.add_argument("--model", type=Path, required=True)
    predict_parser.add_argument("--output", type=Path, help="New output directory (default: experiments/results/NAME)")
    predict_parser.add_argument("--device", default="cpu", choices=("cpu", "mps", "cuda", "auto"))
    predict_parser.add_argument("--include-public", action="store_true", help="Also describe the two public test sets")
    predict_parser.set_defaults(func=predict)
    compare_parser = actions.add_parser("compare")
    compare_parser.add_argument("--names", nargs="+", required=True)
    compare_parser.add_argument("--replicates", type=int, default=2000)
    compare_parser.set_defaults(func=compare)
    benchmark_parser = actions.add_parser("benchmark")
    benchmark_parser.add_argument("--names", nargs="+", required=True)
    benchmark_parser.add_argument("--repeats", type=int, default=3)
    benchmark_parser.set_defaults(func=benchmark)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
