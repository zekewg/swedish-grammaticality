"""Evaluate the selected model through its JSONL interface."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
from sklearn.metrics import matthews_corrcoef, mean_absolute_error, roc_auc_score
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def binary_labels(rows):
    if any(row["label"] not in {"correct", "incorrect", "good", "poor"} for row in rows):
        raise ValueError("Unknown evaluation label")
    return np.asarray([row["label"] in {"correct", "good"} for row in rows], dtype=bool)


def checked_predictions(rows, predictions):
    values = np.asarray(predictions, dtype=float)
    if values.shape != (len(rows),) or not np.isfinite(values).all():
        raise ValueError("Evaluation requires one finite prediction per row")
    if any(isinstance(score, (bool, np.bool_)) for score in predictions):
        raise ValueError("Boolean predictions are not scores")
    if ((values < 0) | (values > 1)).any():
        raise ValueError("Evaluation predictions must be in [0, 1]")
    return values


# Report ranking and threshold metrics, using null for undefined values.
def evaluate_metrics(rows, predictions):
    if not rows:
        raise ValueError("Cannot evaluate an empty labeled slice")
    predictions = checked_predictions(rows, predictions)
    y = np.asarray([r["score"] for r in rows], dtype=float)
    if not np.isfinite(y).all() or ((y < 0) | (y > 1)).any():
        raise ValueError("Evaluation targets must be finite scores in [0, 1]")
    labels = binary_labels(rows)
    predicted = predictions >= .5
    positives = int(labels.sum())
    negatives = len(rows) - positives
    tp = int((labels & predicted).sum())
    tn = int((~labels & ~predicted).sum())
    fn, fp = positives - tp, negatives - tn
    positive_recall = tp / positives if positives else None
    negative_recall = tn / negatives if negatives else None
    both_classes = positives > 0 and negatives > 0
    correlation = float(spearmanr(y, predictions).statistic) if len(set(y)) > 1 and len(set(predictions)) > 1 else None
    return {"n": len(rows), "roc_auc": float(roc_auc_score(labels, predictions)) if both_classes else None,
            "spearman": correlation, "mae": float(mean_absolute_error(y, predictions)),
            "accuracy_at_0_5": (tp + tn) / len(rows),
            "positives": positives, "negatives": negatives,
            "balanced_accuracy_at_0_5": (positive_recall + negative_recall) / 2 if both_classes else None,
            "mcc_at_0_5": float(matthews_corrcoef(labels, predicted)) if both_classes else None,
            "positive_recall_at_0_5": positive_recall, "negative_recall_at_0_5": negative_recall,
            "confusion_at_0_5": {"true_positive": tp, "false_negative": fn, "true_negative": tn, "false_positive": fp}}


# A descriptive, evaluation-label oracle exposes source/class confounding.
def source_diagnostics(rows):
    counts = defaultdict(lambda: {"n": 0, "positives": 0, "negatives": 0})
    for row, positive in zip(rows, binary_labels(rows), strict=True):
        group = counts[row.get("source", "unspecified")]
        group["n"] += 1
        group["positives" if positive else "negatives"] += 1
    counts = dict(sorted(counts.items()))
    correct = sum(max(group["positives"], group["negatives"]) for group in counts.values())
    return {"source_class_counts": counts,
            "source_only_oracle": {"n": len(rows), "correct": correct,
                "accuracy": correct / len(rows) if rows else None,
                "predicted_label_by_source": {source: "correct" if group["positives"] >= group["negatives"] else "incorrect"
                                              for source, group in counts.items()},
                "definition": "Choose each source's majority gold label on this evaluation split; ties choose correct. Descriptive oracle only, not a fitted or out-of-sample baseline."}}


def error_code(row):
    code = row.get("error_type")
    if code is None:
        return "unspecified"
    if not isinstance(code, str):
        raise ValueError("An error code must be a string or null")
    return code.strip() or "unspecified"


# Raw error-code strata contain negatives only; no category AUC is defined.
def negative_error_metrics(rows, predictions):
    predictions = checked_predictions(rows, predictions)
    groups = defaultdict(list)
    for row, positive, prediction in zip(rows, binary_labels(rows), predictions, strict=True):
        if not positive:
            groups[error_code(row)].append(float(prediction))
    result = {}
    for code, scores in sorted(groups.items()):
        accepted = sum(score >= .5 for score in scores)
        result[code] = {"n": len(scores), "false_acceptances_at_0_5": accepted,
                        "correct_rejections_at_0_5": len(scores) - accepted,
                        "false_acceptance_rate_at_0_5": accepted / len(scores)}
    return result


# Retain mean-positive versus each negative ranking, with exact-score ties.
def pair_accuracy(rows, predictions):
    predictions = checked_predictions(rows, predictions)
    groups = defaultdict(list)
    for row, positive, score in zip(rows, binary_labels(rows), predictions, strict=True):
        groups[row["group_id"]].append((row, positive, score))
    outcomes, by_error, error_groups = Counter(), defaultdict(Counter), defaultdict(set)
    both_groups = 0
    for group_id, members in groups.items():
        positive = [score for _, label, score in members if label]
        negative = [(row, score) for row, label, score in members if not label]
        if positive and negative:
            both_groups += 1
            good = float(np.mean(positive))
            for row, score in negative:
                outcome = "win" if good > score else "tie" if good == score else "loss"
                outcomes[outcome] += 1
                code = error_code(row)
                by_error[code][outcome] += 1
                error_groups[code].add(group_id)

    def summarize(counts, group_count):
        total = sum(counts.values())
        return {"paired_comparisons": total,
                "pairwise_accuracy": (counts["win"] + .5 * counts["tie"]) / total if total else None,
                "paired_wins": counts["win"], "paired_ties": counts["tie"], "paired_losses": counts["loss"],
                "paired_groups_with_both_labels": group_count}

    return {**summarize(outcomes, both_groups),
            "paired_by_error_code": {code: summarize(counts, len(error_groups[code])) for code, counts in sorted(by_error.items())},
            "pairwise_definition": "Within each corrected-form group, compare the mean score of positive rows with each negative row. A strict win receives 1, an exact-score tie 0.5, and a loss 0. Categories use the negative row's original error code; groups without both labels are excluded."}


def run_predict(repo, input_path, output_path, device):
    env = dict(os.environ)
    env.update({"GRAMMAR_DEVICE": device, "GRAMMAR_CPU_THREADS": "4", "HF_HUB_OFFLINE": "1",
                "HF_HUB_DISABLE_TELEMETRY": "1", "TOKENIZERS_PARALLELISM": "false"})
    start = time.perf_counter()
    subprocess.run([sys.executable, "predict.py", "--input", str(input_path), "--output", str(output_path)],
                   cwd=repo, env=env, check=True)
    elapsed = time.perf_counter() - start
    input_rows = read_jsonl(input_path)
    outputs = read_jsonl(output_path)
    if len(outputs) != len(input_rows):
        raise ValueError("Prediction count differs from input count")
    for row, result in zip(input_rows, outputs, strict=True):
        if set(result) != {"id", "score"} or result["id"] != row["id"]:
            raise ValueError("Output IDs/order/schema differ from the required interface")
        if not isinstance(result["score"], float):
            raise ValueError("Prediction scores must be JSON floats")
    scores = checked_predictions(input_rows, [r["score"] for r in outputs])
    inference_path = repo / "configs/inference.json"
    inference = json.loads(inference_path.read_text()) if inference_path.is_file() else {}
    return scores, {"whole_process_seconds": elapsed,
        "samples_per_minute": len(outputs) / elapsed * 60,
        "device": device, "cpu_threads": 4, "batch_size": inference.get("batch_size", 16),
        "inference_settings": inference or {"method": "supplied_frozen_encoder_svr", "max_length": 128},
        "timing_scope": "Fresh Python process including imports, cached model load, tokenization, inference and JSONL output; excludes first download"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    parser.add_argument("--skip-baseline", action="store_true")
    parser.add_argument("--reports-dir", type=Path, default=ROOT / "reports",
                        help="Use a fresh directory when evaluating a newly reproduced checkpoint")
    args = parser.parse_args()
    reports = args.reports_dir.resolve()
    reports.mkdir(parents=True, exist_ok=True)
    result = {
        "diagnostic_definitions": {"threshold": "Score >= 0.5 predicts correct/good; this threshold is descriptive, not calibrated on test data.",
            "single_class_slices": "Absent-class recall, balanced accuracy and MCC are null when undefined for a slice; with both gold classes, constant predictions have MCC 0.",
            "error_codes": "Negative-only counts and false-acceptance rates use original error codes without inventing a category AUC; missing codes use the unspecified bucket."},
        "hardware": {"platform": platform.platform(), "cpu_count": os.cpu_count(),
        "python": platform.python_version()}, "metrics": {}}
    if sys.platform == "darwin":
        # Sandboxed Macs may restrict sysctl. Hardware metadata is optional.
        for key, name in (("chip", "machdep.cpu.brand_string"), ("ram_bytes", "hw.memsize")):
            result_info = subprocess.run(["/usr/sbin/sysctl", "-n", name], capture_output=True, text=True)
            if result_info.returncode == 0:
                value = result_info.stdout.strip()
                result["hardware"][key] = int(value) if key == "ram_bytes" else value

    starter_input = ROOT / "upstream/data/test.jsonl"
    starter_gold = read_jsonl(ROOT / "upstream/data/test_labels.jsonl")
    by_id = {row["id"]: row for row in starter_gold}
    ordered_gold = [by_id[row["id"]] for row in read_jsonl(starter_input)]
    candidates = [("finetuned_base", ROOT)]
    if not args.skip_baseline:
        candidates.insert(0, ("starter_svr", ROOT / "baselines/starter"))
    for name, repo in candidates:
        predictions, speed = run_predict(repo, starter_input, reports / f"{name}_starter_{args.device}.jsonl", args.device)
        result["metrics"][name + "_starter"] = {**evaluate_metrics(ordered_gold, predictions), **speed}

    rows = read_jsonl(ROOT / "data/processed/test.jsonl")
    external_input = reports / "dalaj_test_input.jsonl"
    external_input.write_text("".join(json.dumps({"id": r["id"], "text": r["text"]}, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    predictions, speed = run_predict(ROOT, external_input, reports / f"finetuned_base_dalaj_{args.device}.jsonl", args.device)
    external = {**evaluate_metrics(rows, predictions), **speed, **pair_accuracy(rows, predictions),
                **source_diagnostics(rows), "negative_error_code_metrics": negative_error_metrics(rows, predictions)}
    for source in sorted({r["source"] for r in rows}):
        keep = [i for i, r in enumerate(rows) if r["source"] == source]
        external[source] = evaluate_metrics([rows[i] for i in keep], predictions[keep])
    result["metrics"]["finetuned_base_dalaj"] = external
    errors = []
    for label in ["incorrect", "correct"]:
        eligible = [(row, float(score)) for row, score in zip(rows, predictions) if row["label"] == label]
        eligible.sort(key=lambda pair: pair[1], reverse=label == "incorrect")
        errors += [{**row, "prediction": score} for row, score in eligible[:12]]
    (reports / f"error_examples_{args.device}.json").write_text(json.dumps(errors, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    (reports / f"metrics_{args.device}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    for name, metrics in result["metrics"].items():
        rho = metrics["spearman"]
        correlation = "undefined" if rho is None else f"{rho:.3f}"
        print(f"{name}: Spearman {correlation}, ROC-AUC {metrics['roc_auc']:.3f}, "
              f"{metrics['samples_per_minute']:.0f} texts/min")
    print(f"DaLAJ learner ROC-AUC: {external['dalaj_learner']['roc_auc']:.3f}")


if __name__ == "__main__":
    main()
