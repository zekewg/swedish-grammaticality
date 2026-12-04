"""Fine-tune a Swedish acceptability scorer."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, balanced_accuracy_score, matthews_corrcoef, mean_absolute_error, roc_auc_score
import torch
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

ROOT = Path(__file__).resolve().parent


def load_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def select_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu"
        )
    return torch.device(name)


def synchronize(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def metrics(rows: list[dict], predictions: np.ndarray) -> dict:
    gold = np.asarray([row["score"] for row in rows], dtype=np.float64)
    binary = np.asarray([row["label"] == "correct" for row in rows], dtype=bool)
    both_classes = len(set(binary)) == 2
    labels = predictions >= 0.5
    accuracy = float(accuracy_score(binary, labels))
    correlation = spearmanr(gold, predictions).statistic if len(set(gold)) > 1 and len(set(predictions)) > 1 else None
    if correlation is not None and not math.isfinite(correlation):
        correlation = None
    return {
        "n": len(rows),
        "roc_auc": float(roc_auc_score(binary, predictions)) if both_classes else None,
        "spearman": float(correlation) if correlation is not None else None,
        "mae": float(mean_absolute_error(gold, predictions)),
        "accuracy_at_0_5": accuracy,
        "balanced_accuracy_at_0_5": float(balanced_accuracy_score(binary, labels)) if both_classes else accuracy,
        "mcc_at_0_5": float(matthews_corrcoef(binary, labels)) if both_classes else 0.0,
    }


# Assign 80% of DaLAJ weight to the two learner classes.
def training_weights(rows: list[dict], policy: str) -> tuple[list[float], dict]:
    if policy not in {"none", "learner_80"}:
        raise ValueError(f"Unknown source_balance policy: {policy}")
    counts = Counter(f"{r['source']}/{r['label']}" for r in rows if r["source"] != "starter")
    group_weights = {key: 1.0 for key in counts}
    if policy == "learner_80":
        targets = {"dalaj_learner/correct": 0.4, "dalaj_learner/incorrect": 0.4,
                   "dalaj_coursebook/correct": 0.2}
        if set(counts) != set(targets) or not all(counts.values()):
            raise ValueError("learner_80 requires both learner labels and positive coursebook rows")
        total = sum(counts.values())
        group_weights = {key: total * target / counts[key] for key, target in targets.items()}
    weights = [1.0 if r["source"] == "starter" else group_weights[f"{r['source']}/{r['label']}"]
               for r in rows]
    return weights, {"policy": policy, "training_group_counts": dict(counts),
                     "group_weights": group_weights, "total_weight": sum(weights)}


def weighted_bce_sum(logits, targets, weights):
    """Return the summed binary cross-entropy with one weight per example."""
    losses = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    return (losses * weights.reshape_as(losses)).sum()


def selection_value(validation: dict, name: str) -> float:
    value = validation
    for component in name.split("."):
        value = value[component]
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"Invalid validation selection metric: {name}")
    return float(value)


def tokenize(rows: list[dict], tokenizer, max_length: int) -> tuple[list[dict], dict]:
    texts = [row["text"] for row in rows]
    encoded = tokenizer(texts, truncation=False, padding=False, return_attention_mask=True)
    lengths = [len(ids) for ids in encoded["input_ids"]]
    truncated = sum(length > max_length for length in lengths)
    if truncated:
        encoded = tokenizer(texts, truncation=True, max_length=max_length,
                            padding=False, return_attention_mask=True)
    features = [
        {"input_ids": ids, "attention_mask": mask}
        for ids, mask in zip(encoded["input_ids"], encoded["attention_mask"])
    ]
    return features, {
        "count": len(rows), "maximum_tokens": max(lengths, default=0),
        "p95_tokens": float(np.quantile(lengths, 0.95)) if lengths else 0,
        "truncated_at_training_length": truncated,
    }


def batch_indices(features: list[dict], size: int, seed: int | None) -> list[list[int]]:
    indices = list(range(len(features)))
    if seed is None:
        indices.sort(key=lambda i: len(features[i]["input_ids"]))
    else:
        rng = random.Random(seed)
        rng.shuffle(indices)
        pool = size * 32
        indices = [
            i for start in range(0, len(indices), pool)
            for i in sorted(indices[start:start + pool], key=lambda j: len(features[j]["input_ids"]))
        ]
    batches = [indices[i:i + size] for i in range(0, len(indices), size)]
    if seed is not None:
        random.Random(seed + 100_000).shuffle(batches)
    return batches


def collate(features, indices, tokenizer, device, pad_multiple=32):
    # Bound padded lengths to limit MPS graph-cache growth.
    batch = tokenizer.pad([features[i] for i in indices], padding=True,
                          pad_to_multiple_of=pad_multiple, return_tensors="pt")
    return {key: value.to(device) for key, value in batch.items() if key != "token_type_ids"}


def backward_group(model, tokenizer, features, rows, example_weights, group, device, pad_multiple, step):
    """Accumulate gradients for one optimizer step across variable-size microbatches."""
    size = sum(len(indices) for indices in group)
    loss_sum = weight_sum = 0.0
    for indices in group:
        batch = collate(features, indices, tokenizer, device, pad_multiple)
        targets = torch.tensor([[rows[i]["score"]] for i in indices], dtype=torch.float32, device=device)
        weights = torch.tensor([example_weights[i] for i in indices], dtype=torch.float32, device=device)
        weighted_loss = weighted_bce_sum(model(**batch).logits, targets, weights)
        if not torch.isfinite(weighted_loss):
            raise RuntimeError(f"Nonfinite training loss at step {step}")
        # Normalize by example count to preserve source weights across the entire step.
        (weighted_loss / size).backward()
        loss_sum += float(weighted_loss.detach().cpu())
        weight_sum += sum(example_weights[i] for i in indices)
    return loss_sum, weight_sum, size


@torch.inference_mode()
def evaluate(model, tokenizer, features, rows, device, batch_size, pad_multiple=32):
    model.eval()
    predictions = np.empty(len(rows), dtype=np.float64)
    for indices in batch_indices(features, batch_size, seed=None):
        batch = collate(features, indices, tokenizer, device, pad_multiple)
        probabilities = torch.sigmoid(model(**batch).logits[:, 0]).float().cpu().numpy()
        predictions[indices] = probabilities
    result = metrics(rows, predictions)
    for source in sorted({r["source"] for r in rows}):
        keep = [i for i, r in enumerate(rows) if r["source"] == source]
        result[source] = metrics([rows[i] for i in keep], predictions[keep])
    return result, predictions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/train.json")
    parser.add_argument("--output", type=Path, default=ROOT / "models/final")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--max-train", type=int, help="Smoke-test subsample; never used by the final configuration")
    parser.add_argument("--max-validation", type=int)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--epochs-this-run", type=int, help="Checkpoint and return after this many epochs; the learning-rate schedule is unchanged")
    parser.add_argument("--resume", action="store_true", help="Resume the locally saved epoch checkpoint, including optimizer and RNG state")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    config.pop("log_every_steps", None)  # Older recipes also recorded logging frequency.
    output = args.output.resolve()
    if (output / "model.safetensors").exists() and not args.resume:
        raise SystemExit(f"Refusing to overwrite an existing model: {output}")
    output.mkdir(parents=True, exist_ok=True)
    run = ROOT / "runs" / output.name
    run.mkdir(parents=True, exist_ok=True)
    if args.epochs_this_run is not None and args.epochs_this_run < 1:
        raise ValueError("epochs-this-run must be positive")
    resume_path = run / "resume.pt"
    if args.resume and not resume_path.is_file():
        raise FileNotFoundError(f"No local resume state: {resume_path}")

    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.set_num_threads(config["cpu_threads"])
    device = select_device(args.device)

    train_path = ROOT / config["train_file"]
    validation_path = ROOT / config["validation_file"]
    starter_path = ROOT / config["starter_train_file"]
    starter_validation_path = ROOT / config["starter_validation_file"]
    rows = load_rows(train_path)
    starter = load_rows(starter_path)
    if any(r["source"] == "starter" for r in rows):
        raise ValueError("Use DaLAJ-only train.jsonl; starter weighting is explicit in this trainer")
    rows += starter * config["starter_repeats"]
    if args.max_train is not None:
        rows = random.Random(seed).sample(rows, min(args.max_train, len(rows)))
    example_weights, _ = training_weights(rows, config.get("source_balance", "none"))
    selection_metric = config.get("selection_metric", "roc_auc")
    patience = config.get("early_stopping_patience")
    min_delta = float(config.get("early_stopping_min_delta", 0.0))
    if patience is not None and (type(patience) is not int or patience < 1):
        raise ValueError("early_stopping_patience must be a positive integer or null")
    if min_delta < 0 or not math.isfinite(min_delta):
        raise ValueError("early_stopping_min_delta must be finite and nonnegative")
    validation = load_rows(validation_path)
    if args.max_validation is not None:
        validation = random.Random(seed + 1).sample(validation, min(args.max_validation, len(validation)))
    starter_validation = load_rows(starter_validation_path)

    tokenizer = AutoTokenizer.from_pretrained(
        config["base_model"], revision=config["base_revision"], cache_dir=ROOT / "cache/huggingface",
        trust_remote_code=False,
    )
    model_config = AutoConfig.from_pretrained(
        config["base_model"], revision=config["base_revision"], cache_dir=ROOT / "cache/huggingface",
        trust_remote_code=False,
    )
    model_config.num_labels = 1
    model_config.problem_type = "multi_label_classification"
    model_config.id2label = {0: "grammatical"}
    model_config.label2id = {"grammatical": 0}
    if model_config.model_type == "modernbert":
        model_config.classifier_pooling = "mean"
        model_config.classifier_dropout = config["dropout"]
        model_config.reference_compile = False
    model_location = run / "latest" if args.resume else config["base_model"]
    model = AutoModelForSequenceClassification.from_pretrained(
        model_location, revision=None if args.resume else config["base_revision"], config=model_config,
        cache_dir=ROOT / "cache/huggingface", attn_implementation="sdpa", trust_remote_code=False,
    ).to(device)
    if sum(p.numel() for p in model.parameters()) >= 1_300_000_000:
        raise ValueError("Model exceeds the assignment parameter limit")
    train_features, _ = tokenize(rows, tokenizer, config["max_length"])
    validation_features, _ = tokenize(validation, tokenizer, config["max_length"])
    starter_features, _ = tokenize(starter_validation, tokenizer, config["max_length"])
    num_batches = math.ceil(len(rows) / config["batch_size"])
    steps_per_epoch = math.ceil(num_batches / config["gradient_accumulation"])
    total_steps = steps_per_epoch * config["epochs"]
    if args.max_steps is not None:
        total_steps = min(total_steps, args.max_steps)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"], foreach=False,
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(total_steps * config["warmup_ratio"]), num_training_steps=total_steps,
    )
    data_hashes = {
        str(path.relative_to(ROOT)): sha256(path)
        for path in (train_path, validation_path, starter_path, starter_validation_path)
    }
    print(f"Training on {len(rows):,} examples on {device}. Selecting by {selection_metric}.", flush=True)
    history = []
    best_auc = -1.0
    global_step = 0
    trained_samples = 0
    first_epoch = 0
    prior_elapsed = 0.0
    early_best = -1.0
    epochs_without_improvement = 0
    stopped_early = False
    run_settings = {"max_train": args.max_train, "max_validation": args.max_validation,
                    "max_steps": args.max_steps, "device": str(device)}
    if args.resume:
        # Restore the saved optimizer and random state.
        state = torch.load(resume_path, map_location="cpu", weights_only=True)
        saved_config = dict(state["config"])
        saved_config.pop("log_every_steps", None)
        if saved_config != config or state["data_sha256"] != data_hashes:
            raise ValueError("Resume configuration or training data changed")
        if state.get("schema_version") != 3 or any(
            state["runtime_signature"].get(key) != value for key, value in run_settings.items()
        ):
            raise ValueError("Resume subset, schedule, device or checkpoint schema changed")
        if state.get("latest_model_sha256") != sha256(run / "latest/model.safetensors"):
            raise ValueError("Latest weights do not match the optimizer/RNG checkpoint; refusing a mixed checkpoint")
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        random.setstate(state["python_rng"])
        ns = state["numpy_rng"]
        np.random.set_state((ns[0], np.asarray(ns[1], dtype=np.uint32), ns[2], ns[3], ns[4]))
        torch.set_rng_state(state["torch_rng"])
        if device.type == "mps":
            torch.mps.set_rng_state(state["device_rng"])
        elif device.type == "cuda":
            torch.cuda.set_rng_state_all(state["device_rng"])
        first_epoch, global_step = state["next_epoch"], state["global_step"]
        trained_samples, prior_elapsed = state["trained_samples"], state["elapsed_seconds"]
        history, best_auc = state["history"], state["best_auc"]
        early_best = state.get("early_best", best_auc)
        epochs_without_improvement = state.get("epochs_without_improvement", 0)
        stopped_early = state.get("stopped_early", False)
    start = time.perf_counter()
    elapsed = lambda: prior_elapsed + time.perf_counter() - start
    if global_step >= total_steps or stopped_early:
        print(f"Training already finished at step {global_step}.")
        return
    for epoch in range(first_epoch, config["epochs"]):
        model.train()
        epoch_loss = 0.0
        epoch_weight = 0.0
        batches = batch_indices(train_features, config["batch_size"], seed + epoch)
        accumulation = config["gradient_accumulation"]
        for first in range(0, len(batches), accumulation):
            group = batches[first:first + accumulation]
            optimizer.zero_grad(set_to_none=True)
            loss, weight, samples = backward_group(
                model, tokenizer, train_features, rows, example_weights, group, device,
                config["pad_to_multiple_of"], global_step,
            )
            epoch_loss += loss
            epoch_weight += weight
            trained_samples += samples
            torch.nn.utils.clip_grad_norm_(model.parameters(), config["max_grad_norm"])
            optimizer.step()
            scheduler.step()
            global_step += 1
            if global_step >= total_steps:
                break
        val_metrics, _ = evaluate(model, tokenizer, validation_features, validation, device, config["eval_batch_size"], config["pad_to_multiple_of"])
        starter_metrics, _ = evaluate(model, tokenizer, starter_features, starter_validation, device, config["eval_batch_size"], config["pad_to_multiple_of"])
        selected_value = selection_value(val_metrics, selection_metric)
        selected = selected_value > best_auc
        if selected_value > early_best + min_delta:
            early_best, epochs_without_improvement = selected_value, 0
        else:
            epochs_without_improvement += 1
        stopped_early = patience is not None and epochs_without_improvement >= patience
        record = {"epoch": epoch + 1, "step": global_step, "train_loss": epoch_loss / epoch_weight,
            "validation": val_metrics, "starter_validation": starter_metrics, "selected": selected,
            "selection_metric": selection_metric, "selection_value": selected_value,
            "epochs_without_improvement": epochs_without_improvement, "stopped_early": stopped_early,
            "elapsed_seconds": elapsed()}
        history.append(record)
        starter_auc = starter_metrics["roc_auc"]
        starter_display = "n/a" if starter_auc is None else f"{starter_auc:.4f}"
        print(f"Epoch {epoch + 1}/{config['epochs']}  loss {record['train_loss']:.4f}  "
              f"{selection_metric} {selected_value:.4f}  starter AUC {starter_display}"
              + ("  (best)" if selected else ""), flush=True)
        if selected:
            best_auc = selected_value
            model.save_pretrained(output, safe_serialization=True)
            tokenizer.save_pretrained(output)
            (output / "training_config.json").write_text(json.dumps(config, indent=2) + "\n")
            (output / "selection.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
        (run / "history.json").write_text(json.dumps(history, indent=2, allow_nan=False) + "\n")
        # Save optimizer and random state separately from the selected model.
        model.save_pretrained(run / "latest", safe_serialization=True)
        ns = np.random.get_state()
        device_rng = torch.mps.get_rng_state() if device.type == "mps" else (
            torch.cuda.get_rng_state_all() if device.type == "cuda" else None
        )
        state = {"schema_version": 3, "config": config, "data_sha256": data_hashes,
            "runtime_signature": run_settings, "latest_model_sha256": sha256(run / "latest/model.safetensors"),
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "python_rng": random.getstate(), "numpy_rng": (ns[0], ns[1].tolist(), ns[2], ns[3], ns[4]),
            "torch_rng": torch.get_rng_state(), "device_rng": device_rng,
            "next_epoch": epoch + 1, "global_step": global_step, "trained_samples": trained_samples,
            "elapsed_seconds": elapsed(), "history": history, "best_auc": best_auc,
            "early_best": early_best, "epochs_without_improvement": epochs_without_improvement,
            "stopped_early": stopped_early}
        torch.save(state, run / "resume.tmp")
        os.replace(run / "resume.tmp", resume_path)
        if args.epochs_this_run is not None and epoch + 1 - first_epoch >= args.epochs_this_run:
            break
        if global_step >= total_steps or stopped_early:
            break
    best = max(history, key=lambda epoch: epoch["selection_value"])
    print(f"Selected epoch {best['epoch']} ({selection_metric} {best['selection_value']:.4f}). "
          f"Checkpoint: {output}")


if __name__ == "__main__":
    main()
