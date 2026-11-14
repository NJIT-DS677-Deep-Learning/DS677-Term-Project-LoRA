"""
Download the project datasets and base model ONCE and save local copies.

Datasets (GLUE, full splits): SST-2, QNLI, RTE  -> Parquet files from the Hugging Face Hub
Model: FacebookAI/roberta-base (tokenizer + weights) -> saved with `save_pretrained`

We download the Parquet files directly with `huggingface_hub` (already installed with
transformers) instead of `datasets.load_dataset`, because the ds677 environment ships an
old `datasets` version that cannot load Hub datasets by repo id. Parquet is read with pandas.

Run on the Wulver LOGIN node (it has internet; compute nodes may not):
    bash experiments/wulver/download_data.sh
"""
import argparse
import glob
import json
import os

import pandas as pd
from huggingface_hub import snapshot_download
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Expected sizes of the official GLUE splits (test labels are hidden = -1).
TASKS = {
    "sst2": {"train": 67349, "validation": 872, "test": 1821},
    "qnli": {"train": 104743, "validation": 5463, "test": 5463},
    "rte": {"train": 2490, "validation": 277, "test": 3000},
}
GLUE_REPO = "nyu-mll/glue"
MODEL_NAME = "FacebookAI/roberta-base"


def load_split(task_dir, split):
    files = sorted(glob.glob(os.path.join(task_dir, f"{split}-*.parquet")))
    if not files:
        raise FileNotFoundError(f"no parquet files for '{split}' in {task_dir}")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def main():
    default_root = os.path.join("/course/2026/fall/ds/677/ikoutis", os.environ.get("USER", ""), "lora_project")
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=os.environ.get("PROJECT_ROOT", default_root),
                   help="where data/ and models/ are stored (outside the git repo)")
    args = p.parse_args()

    glue_dir = os.path.join(args.root, "data", "glue")
    model_dir = os.path.join(args.root, "models", "roberta-base")
    os.makedirs(glue_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    summary = {"root": args.root, "datasets": {}}

    # ---- 1. datasets: download only the three task folders of the GLUE repo ----
    snapshot_download(repo_id=GLUE_REPO, repo_type="dataset", local_dir=glue_dir,
                      allow_patterns=[f"{t}/*.parquet" for t in TASKS])

    for task, expected in TASKS.items():
        task_dir = os.path.join(glue_dir, task)
        info = {}
        for split, n_expected in expected.items():
            df = load_split(task_dir, split)
            info[split] = {"rows": len(df), "expected": n_expected, "ok": len(df) == n_expected,
                           "labels": {int(k): int(v) for k, v in df["label"].value_counts().sort_index().items()},
                           "columns": list(df.columns)}
        summary["datasets"][task] = info
        print(f"[{task}] " + ", ".join(f"{s}={v['rows']} ({'OK' if v['ok'] else 'MISMATCH'})"
                                       for s, v in info.items()), flush=True)

    # ---- 2. model ----
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    mdl = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    tok.save_pretrained(model_dir)
    mdl.save_pretrained(model_dir)

    # verify the model loads offline
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    mdl = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True)
    out = mdl(**tok("a quick sanity check", return_tensors="pt"))
    summary["model"] = {
        "name": MODEL_NAME,
        "path": model_dir,
        "parameters": sum(p.numel() for p in mdl.parameters()),
        "logits_shape": list(out.logits.shape),
    }
    print(f"[model] {MODEL_NAME}: {summary['model']['parameters']:,} parameters, saved to {model_dir}", flush=True)

    with open(os.path.join(args.root, "data_check.json"), "w") as f:
        json.dump(summary, f, indent=2)
    all_ok = all(v["ok"] for t in summary["datasets"].values() for v in t.values())
    print("\n=== DATA + MODEL SAVED AND VERIFIED ===" if all_ok
          else "\n!!! SOME SPLIT SIZES DO NOT MATCH - check data_check.json")


if __name__ == "__main__":
    main()
