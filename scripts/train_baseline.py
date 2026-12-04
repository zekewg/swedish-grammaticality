"""Train the supplied frozen-encoder baseline."""
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "baselines/starter"))

import joblib
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from transformers import set_seed
from predict import MODEL, REVISION, embed, load_encoder

set_seed(0)
start = time.perf_counter()
rows = [json.loads(line) for line in (ROOT / "upstream/data/train.jsonl").read_text(encoding="utf-8").splitlines()]
tokenizer, model = load_encoder("cpu")
vectors = embed([r["text"] for r in rows], tokenizer, model)
regressor = make_pipeline(StandardScaler(), SVR(C=1.0)).fit(vectors, [r["score"] for r in rows])
joblib.dump(regressor, ROOT / "baselines/starter/svr.joblib")
report = {"base_model": MODEL, "base_revision": REVISION, "seed": 0, "n_train": len(rows),
          "max_length": 128, "batch_size": 16, "device": "cpu", "cpu_threads": 4,
          "training_seconds_including_first_download": time.perf_counter() - start}
(ROOT / "reports").mkdir(exist_ok=True)
(ROOT / "reports/baseline_training.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report), flush=True)
