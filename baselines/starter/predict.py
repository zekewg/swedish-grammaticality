"""Pinned reproduction of the assignment's frozen-encoder/SVR baseline."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import joblib
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
MODEL = "AI-Sweden-Models/ModernBERT-large"
REVISION = "0a09cfa4497b5bd27de448bdfee168f300dea96d"


def load_encoder(device="cpu"):
    torch.set_num_threads(int(os.environ.get("GRAMMAR_CPU_THREADS", "4")))
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, cache_dir=ROOT / "cache/huggingface")
    model = AutoModel.from_pretrained(
        MODEL, revision=REVISION, cache_dir=ROOT / "cache/huggingface",
        attn_implementation="sdpa", reference_compile=False,
    ).to(device).eval()
    return tokenizer, model


@torch.inference_mode()
def embed(texts, tokenizer, model, batch_size=16):
    embeddings = []
    device = next(model.parameters()).device
    for first in range(0, len(texts), batch_size):
        batch = tokenizer(texts[first:first + batch_size], padding=True, truncation=True, max_length=128, return_tensors="pt")
        ids, mask = batch["input_ids"].to(device), batch["attention_mask"].to(device)
        hidden = model(input_ids=ids, attention_mask=mask).last_hidden_state.float()
        weights = mask.unsqueeze(-1).float()
        embeddings.append(((hidden * weights).sum(1) / weights.sum(1)).cpu())
    return torch.cat(embeddings).numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", default=HERE / "svr.joblib", type=Path)
    parser.add_argument("--device", default=os.environ.get("GRAMMAR_DEVICE", "cpu"))
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines()]
    tokenizer, model = load_encoder(args.device)
    regressor = joblib.load(args.model)
    predictions = np.clip(regressor.predict(embed([r["text"] for r in rows], tokenizer, model)), 0, 1)
    with args.output.open("w", encoding="utf-8") as stream:
        for row, pred in zip(rows, predictions):
            stream.write(json.dumps({"id": row["id"], "score": float(pred)}, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
