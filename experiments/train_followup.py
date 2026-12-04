"""Train controlled encoder and synthetic-data comparisons."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
import time
import uuid

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import numpy as np
import torch
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer
from transformers import get_linear_schedule_with_warmup
import train
from src.data_groups import normalized

RELATIONS = ((0, 1), (1, 2), (0, 2))
LEVELS = ("clean", "mild", "severe")


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    with temp.open("w", encoding="utf-8") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def atomic_json(path: Path, data) -> None:
    atomic_text(path, json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def load_families(path: Path, grades: dict[str, float]) -> list[dict]:
    families = train.load_rows(path)
    seen_ids, seen_texts = set(), set()
    if not families:
        raise ValueError("Synthetic family file is empty")
    for family in families:
        fid = family.get("family_id")
        if not isinstance(fid, str) or not fid or fid in seen_ids:
            raise ValueError("Synthetic family IDs must be nonempty and unique")
        seen_ids.add(fid)
        variants = family.get("variants", family)
        for level in LEVELS:
            value = variants.get(level)
            text = value.get("text") if isinstance(value, dict) else value
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Missing {level} text in synthetic family {fid}")
            identity = normalized(text)
            if identity in seen_texts:
                raise ValueError(f"Repeated synthetic text in family {fid}")
            seen_texts.add(identity)
            family[level] = text
            if level not in grades or not 0 <= float(grades[level]) <= 1:
                raise ValueError(f"Invalid weak synthetic grade for {level}")
    return families


# Replace fixed slots; original weights are computed BEFORE replacement.
def make_mixture(rows: list[dict], weights: list[float], families: list[dict],
                 config: dict) -> tuple[list[dict], list[float]]:
    mixed, mixed_weights = list(rows), list(weights)
    repeats = int(config.get("synthetic_repeats", 4))
    if repeats < 1:
        raise ValueError("synthetic_repeats must be positive")
    grades = config.get("synthetic_grades", {"clean": .95, "mild": .45, "severe": .20})
    synthetic = [
        {"id": f"synthetic:{f['family_id']}:{level}:{repeat}", "group_id": f["family_id"],
         "text": f[level], "score": float(grades[level]),
         "label": "correct" if level == "clean" else "incorrect", "source": "synthetic",
         "synthetic_level": level, "synthetic_family": f["family_id"]}
        for repeat in range(repeats) for f in families for level in LEVELS
    ]
    count = len(synthetic)
    expected = int(config.get("synthetic_replacement_count", 3600))
    if count != expected or count >= len(rows):
        raise ValueError(f"Expected {expected} replacements, got {count}, of {len(rows)} original presentations")
    seed = int(config.get("synthetic_replacement_seed", 2718))
    slots = sorted(random.Random(seed).sample(range(len(rows)), count))
    random.Random(seed + 1).shuffle(synthetic)
    for slot, row in zip(slots, synthetic, strict=True):
        mixed[slot], mixed_weights[slot] = row, 1.0
    return mixed, mixed_weights


# Order by effective batch, then split, preserving the incumbent's groups.
def effective_groups(features: list[dict], microbatch: int, accumulation: int,
                     seed: int) -> list[list[list[int]]]:
    if microbatch < 1 or accumulation < 1:
        raise ValueError("Batch size and gradient accumulation must be positive")
    size = microbatch * accumulation
    batches = train.batch_indices(features, size, seed)
    return [[batch[i:i + microbatch] for i in range(0, len(batch), microbatch)]
            for batch in batches]


# Cycle shuffled whole families; rotate all three within-family relations.
def pair_schedule(families: int, steps: int, pairs_per_step: int, seed: int) -> list[list[tuple[int, int, int]]]:
    if families < 1 or steps < 1 or pairs_per_step < 1:
        raise ValueError("Pair schedule needs families, steps, and positive pair count")
    rng, counts, pool, cursor = random.Random(seed), [0] * families, [], 0
    schedule = []
    for _ in range(steps):
        batch = []
        for _ in range(pairs_per_step):
            if cursor == len(pool):
                pool, cursor = list(range(families)), 0
                rng.shuffle(pool)
            family = pool[cursor]
            cursor += 1
            better, worse = RELATIONS[counts[family] % len(RELATIONS)]
            counts[family] += 1
            batch.append((family, better, worse))
        schedule.append(batch)
    return schedule


def configure_trainable(model, freeze_encoder: bool) -> None:
    if freeze_encoder:
        if model.base_model is model:
            raise ValueError("Cannot identify a distinct encoder to freeze")
        model.base_model.requires_grad_(False)
    if not any(parameter.requires_grad for parameter in model.parameters()):
        raise ValueError("No trainable scoring head parameters")


def ordinal_pair_loss(logits):
    pairs = logits.reshape(-1, 2)
    return torch.nn.functional.softplus(-(pairs[:, 0] - pairs[:, 1])).mean()


def validate_resume(state: dict, config: dict, hashes: dict, runtime_signature: dict,
                    latest_hash: str) -> None:
    if state.get("schema_version") != 4:
        raise ValueError("Unknown follow-up checkpoint schema")
    saved_config = {k: v for k, v in state["config"].items() if k != "log_every_steps"}
    if saved_config != config or state["data_sha256"] != hashes:
        raise ValueError("Resume configuration or training data changed")
    if any(state["runtime_signature"].get(key) != value for key, value in runtime_signature.items()):
        raise ValueError("Resume subset, schedule or device changed")
    if state.get("latest_model_sha256") != latest_hash:
        raise ValueError("Latest weights and optimizer/RNG checkpoint do not match")


def write_predictions(path: Path, rows: list[dict], predictions) -> None:
    atomic_text(path, "".join(json.dumps({"id": r["id"], "score": float(p)},
                                          ensure_ascii=False, allow_nan=False) + "\n"
                              for r, p in zip(rows, predictions)))


def save_model(model, tokenizer, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    # Finish serializing the checkpoint before replacing its files.
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        staging = Path(temporary)
        model.save_pretrained(staging, safe_serialization=True, max_shard_size="20GB")
        tokenizer.save_pretrained(staging)
        for file in staging.iterdir():
            os.replace(file, destination / file.name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--max-train", type=int)
    parser.add_argument("--max-validation", type=int)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--epochs-this-run", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    config.pop("log_every_steps", None)
    output, run = args.output.resolve(), ROOT / "runs" / args.output.resolve().name
    if output == run or output == run / "latest":
        raise ValueError("Best-output and continuation directories must be distinct")
    if not args.resume and ((output.exists() and any(output.iterdir())) or
                            (run.exists() and any(run.iterdir()))):
        raise SystemExit("Refusing to overwrite an existing output or run; choose a fresh name")
    if args.epochs_this_run is not None and args.epochs_this_run < 1:
        raise ValueError("epochs-this-run must be positive")
    for name in ("max_train", "max_validation", "max_steps"):
        if getattr(args, name) is not None and getattr(args, name) < 1:
            raise ValueError(f"{name} must be positive")
    save_optimizer = bool(config.get("save_optimizer", True))
    if args.resume and not save_optimizer:
        raise ValueError("This condition uses model-only checkpoints and cannot resume training")
    if args.epochs_this_run is not None and not save_optimizer:
        raise ValueError("Model-only conditions must run their complete schedule in one invocation")
    resume_path = run / "resume.pt"
    if args.resume and not resume_path.is_file():
        raise FileNotFoundError("No complete optimizer/RNG checkpoint exists")
    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.set_num_threads(config["cpu_threads"])
    device = train.select_device(args.device)
    train_path, val_path, starter_path, starter_val_path = [
        ROOT / config[key] for key in ("train_file", "validation_file", "starter_train_file", "starter_validation_file")]
    if len({p.resolve() for p in (train_path, val_path, starter_path, starter_val_path)}) != 4:
        raise ValueError("Training and validation files must be separate")
    paths = [train_path, val_path, starter_path, starter_val_path]
    rows = train.load_rows(train_path)
    if any(r["source"] == "starter" for r in rows):
        raise ValueError("Main training file must contain DaLAJ only")
    rows += train.load_rows(starter_path) * config["starter_repeats"]
    weights, _ = train.training_weights(rows, config.get("source_balance", "none"))
    validation, starter_validation = train.load_rows(val_path), train.load_rows(starter_val_path)
    families = []
    grades = config.get("synthetic_grades", {"clean": .95, "mild": .45, "severe": .20})
    if config.get("synthetic_file"):
        synthetic_path = ROOT / config["synthetic_file"]
        paths.append(synthetic_path)
        families = load_families(synthetic_path, grades)
        validation_texts = {normalized(r["text"]) for r in validation + starter_validation}
        if any(normalized(f[level]) in validation_texts for f in families for level in LEVELS):
            raise ValueError("Synthetic training data exactly overlaps validation text")
        rows, weights = make_mixture(rows, weights, families, config)
    if args.max_train is not None:
        keep = random.Random(seed).sample(range(len(rows)), min(args.max_train, len(rows)))
        rows, weights = [rows[i] for i in keep], [weights[i] for i in keep]
    if args.max_validation is not None:
        validation = random.Random(seed + 1).sample(validation, min(args.max_validation, len(validation)))
    coefficient = float(config.get("pairwise_coefficient", 0.0))
    pair_count = int(config.get("pairs_per_step", 4))
    if not math.isfinite(coefficient) or coefficient < 0 or pair_count < 1:
        raise ValueError("Invalid pairwise coefficient or sampling count")
    if coefficient and not families:
        raise ValueError("Pairwise objective requires the same declared synthetic families")
    selection_metric = config.get("selection_metric", "dalaj_learner.roc_auc")
    patience, min_delta = config.get("early_stopping_patience"), float(config.get("early_stopping_min_delta", 0.0))
    if patience is not None and (type(patience) is not int or patience < 1):
        raise ValueError("Invalid early-stopping patience")
    if min_delta < 0 or not math.isfinite(min_delta):
        raise ValueError("Invalid early-stopping improvement")
    cache = ROOT / config.get("cache_dir", "cache/huggingface")
    common = {"revision": config["base_revision"], "cache_dir": cache, "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(config["base_model"], **common)
    model_config = AutoConfig.from_pretrained(config["base_model"], **common)
    model_config.num_labels = 1
    model_config.problem_type = "multi_label_classification"
    model_config.id2label, model_config.label2id = {0: "grammatical"}, {"grammatical": 0}
    if model_config.model_type != "modernbert":
        raise ValueError("This follow-up is specified for ModernBERT only")
    model_config.classifier_pooling, model_config.classifier_dropout = "mean", config["dropout"]
    model_config.reference_compile = False
    model = AutoModelForSequenceClassification.from_pretrained(
        run / "latest" if args.resume else config["base_model"],
        revision=None if args.resume else config["base_revision"], config=model_config,
        cache_dir=cache, attn_implementation="sdpa", trust_remote_code=False,
    ).to(device)
    parameters = sum(p.numel() for p in model.parameters())
    if parameters >= 1_300_000_000:
        raise ValueError("Model exceeds the assignment parameter limit")
    configure_trainable(model, bool(config.get("freeze_encoder", False)))
    train_features, _ = train.tokenize(rows, tokenizer, config["max_length"])
    val_features, _ = train.tokenize(validation, tokenizer, config["max_length"])
    starter_features, _ = train.tokenize(starter_validation, tokenizer, config["max_length"])
    pair_rows = [{"text": f[level]} for f in families for level in LEVELS]
    pair_features, pair_lengths = train.tokenize(pair_rows, tokenizer, config["max_length"]) if families else ([], None)
    if coefficient and pair_lengths["truncated_at_training_length"]:
        raise ValueError("Pairwise examples must fit entirely in the single-sentence training window")
    microbatch, accumulation = int(config["batch_size"]), int(config["gradient_accumulation"])
    if microbatch < 1 or accumulation < 1:
        raise ValueError("Batch size and gradient accumulation must be positive")
    steps_per_epoch = math.ceil(len(rows) / (microbatch * accumulation))
    total_steps = steps_per_epoch * int(config["epochs"])
    if args.max_steps is not None:
        total_steps = min(total_steps, args.max_steps)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
        lr=config["learning_rate"], weight_decay=config["weight_decay"], foreach=False)
    scheduler = get_linear_schedule_with_warmup(optimizer,
        num_warmup_steps=int(total_steps * config["warmup_ratio"]), num_training_steps=total_steps)
    if save_optimizer:
        hashes = {str(path.relative_to(ROOT)): train.sha256(path) for path in paths}
        run_settings = {"max_train": args.max_train, "max_validation": args.max_validation,
                        "max_steps": args.max_steps, "device": str(device)}
    history, best_auc, global_step, trained_samples = [], -1.0, 0, 0
    pair_presentations, first_epoch, prior_elapsed, early_best = 0, 0, 0.0, -1.0
    epochs_without_improvement, stopped_early = 0, False
    if args.resume:
        state = torch.load(resume_path, map_location="cpu", weights_only=True)
        validate_resume(state, config, hashes, run_settings, train.sha256(run / "latest/model.safetensors"))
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
        pair_presentations = state["pair_presentations"]
        history, best_auc = state["history"], state["best_auc"]
        early_best = state["early_best"]
        epochs_without_improvement, stopped_early = state["epochs_without_improvement"], state["stopped_early"]
        del state
    output.mkdir(parents=True, exist_ok=True)
    run.mkdir(parents=True, exist_ok=True)
    print(f"{output.name}: {len(rows):,} training examples on {device}, checkpoint metric {selection_metric}", flush=True)
    start = time.perf_counter()
    elapsed = lambda: prior_elapsed + time.perf_counter() - start
    if global_step >= total_steps or stopped_early:
        print(f"Already finished at step {global_step}; best validation score {best_auc:.4f}")
        return
    stop = False
    for epoch in range(first_epoch, config["epochs"]):
        model.train()
        epoch_loss, epoch_weight, epoch_pair_loss, epoch_pairs, epoch_samples = 0.0, 0.0, 0.0, 0, 0
        groups = effective_groups(train_features, microbatch, accumulation, seed + epoch)
        pairs = pair_schedule(len(families), len(groups), pair_count,
                              int(config.get("pairwise_seed", 31415)) + epoch) if coefficient else None
        for group_index, group in enumerate(groups):
            total_in_group = sum(len(indices) for indices in group)
            optimizer.zero_grad(set_to_none=True)
            for indices in group:
                batch = train.collate(train_features, indices, tokenizer, device, config["pad_to_multiple_of"])
                labels = torch.tensor([[rows[i]["score"]] for i in indices], dtype=torch.float32, device=device)
                logits = model(**batch).logits
                sample_weights = torch.tensor([weights[i] for i in indices], dtype=torch.float32, device=device)
                weighted_loss = train.weighted_bce_sum(logits, labels, sample_weights)
                if not torch.isfinite(weighted_loss):
                    raise RuntimeError(f"Nonfinite BCE at step {global_step}")
                (weighted_loss / total_in_group).backward()
                epoch_loss += float(weighted_loss.detach().cpu())
                epoch_weight += sum(weights[i] for i in indices)
                epoch_samples += len(indices)
                trained_samples += len(indices)
            if coefficient:
                # Evaluate each better/worse pair in the same forward pass.
                indices = [family * len(LEVELS) + level for family, better, worse in pairs[group_index]
                           for level in (better, worse)]
                batch = train.collate(pair_features, indices, tokenizer, device, config["pad_to_multiple_of"])
                logits = model(**batch).logits[:, 0].reshape(-1, 2)
                pair_loss = ordinal_pair_loss(logits)
                if not torch.isfinite(pair_loss):
                    raise RuntimeError(f"Nonfinite pairwise loss at step {global_step}")
                (coefficient * pair_loss).backward()
                epoch_pair_loss += float(pair_loss.detach().cpu()) * pair_count
                epoch_pairs += pair_count
                pair_presentations += pair_count
            grad_norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], config["max_grad_norm"])
            if not torch.isfinite(grad_norm):
                raise RuntimeError(f"Nonfinite gradient at step {global_step}")
            optimizer.step()
            scheduler.step()
            global_step += 1
            if global_step >= total_steps:
                stop = True
                break
        val_metrics, val_predictions = train.evaluate(model, tokenizer, val_features, validation,
            device, config["eval_batch_size"], config["pad_to_multiple_of"])
        starter_metrics, starter_predictions = train.evaluate(model, tokenizer, starter_features, starter_validation,
            device, config["eval_batch_size"], config["pad_to_multiple_of"])
        value = train.selection_value(val_metrics, selection_metric)
        selected = value > best_auc
        if value > early_best + min_delta:
            early_best, epochs_without_improvement = value, 0
        else:
            epochs_without_improvement += 1
        stopped_early = patience is not None and epochs_without_improvement >= patience
        record = {"epoch": epoch + 1, "step": global_step,
            "train_loss": epoch_loss / epoch_weight, "train_bce_per_example": epoch_loss / epoch_samples,
            "train_pairwise_mean": epoch_pair_loss / epoch_pairs if epoch_pairs else None,
            "training_presentations_this_epoch": epoch_samples, "pair_presentations_this_epoch": epoch_pairs,
            "validation": val_metrics, "starter_validation": starter_metrics,
            "selected": selected, "selection_metric": selection_metric, "selection_value": value,
            "epochs_without_improvement": epochs_without_improvement, "stopped_early": stopped_early,
            "elapsed_seconds": elapsed()}
        history.append(record)
        if selected:
            best_auc = value
            save_model(model, tokenizer, output)
            atomic_json(output / "training_config.json", config)
            atomic_json(output / "selection.json", record)
            write_predictions(run / "selected_validation_predictions.jsonl", validation, val_predictions)
            write_predictions(run / "selected_starter_validation_predictions.jsonl", starter_validation, starter_predictions)
        atomic_json(run / "history.json", history)
        if save_optimizer:
            latest = run / "latest"
            save_model(model, tokenizer, latest)
            ns = np.random.get_state()
            device_rng = torch.mps.get_rng_state() if device.type == "mps" else (
                torch.cuda.get_rng_state_all() if device.type == "cuda" else None)
            state = {"schema_version": 4, "config": config, "data_sha256": hashes,
                "runtime_signature": run_settings, "latest_model_sha256": train.sha256(latest / "model.safetensors"),
                "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "python_rng": random.getstate(), "numpy_rng": (ns[0], ns[1].tolist(), ns[2], ns[3], ns[4]),
                "torch_rng": torch.get_rng_state(), "device_rng": device_rng,
                "next_epoch": epoch + 1, "global_step": global_step, "trained_samples": trained_samples,
                "pair_presentations": pair_presentations, "elapsed_seconds": elapsed(), "history": history,
                "best_auc": best_auc, "early_best": early_best,
                "epochs_without_improvement": epochs_without_improvement, "stopped_early": stopped_early}
            temp = run / ("resume.pt.tmp-" + uuid.uuid4().hex)
            with temp.open("wb") as stream:
                torch.save(state, stream)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp, resume_path)
            del state
        marker = " (selected)" if selected else ""
        print(f"Epoch {epoch + 1}: loss {record['train_loss']:.4f}, {selection_metric} {value:.4f}{marker}", flush=True)
        if (args.epochs_this_run is not None and epoch + 1 - first_epoch >= args.epochs_this_run) or stop or stopped_early:
            break
    train.synchronize(device)
    best_epoch = next(item["epoch"] for item in history if item["selection_value"] == best_auc)
    print(f"Selected epoch {best_epoch}: {selection_metric} {best_auc:.4f}. Model: {output}")


if __name__ == "__main__":
    main()
