"""
Download the project datasets and base model ONCE and save local copies.

Datasets (GLUE, full splits): SST-2, QNLI, RTE  -> saved with `save_to_disk`
Model: FacebookAI/roberta-base (tokenizer + weights) -> saved with `save_pretrained`

Run on the Wulver LOGIN node (it has internet; compute nodes may not):
    bash experiments/wulver/download_data.sh

All later training jobs load these local copies offline, so every team member
and every run uses exactly the same data and model files.
"""
import argparse
import json
import os
from collections import Counter

from datasets import load_dataset, load_from_disk
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Expected sizes of the official GLUE splits (test labels are hidden = -1).
TASKS = {
    "sst2": {"train": 67349, "validation": 872, "test": 1821},
    "qnli": {"train": 104743, "validation": 5463, "test": 5463},
    "rte": {"train": 2490, "validation": 277, "test": 3000},
}
MODEL_NAME = "FacebookAI/roberta-base"


def main():
    default_root = os.path.join("/course/2026/fall/ds/677/ikoutis", os.environ.get("USER", ""), "lora_project")
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=os.environ.get("PROJECT_ROOT", default_root),
                   help="where data/ and models/ are stored (outside the git repo)")
    args = p.parse_args()

    data_dir = os.path.join(args.root, "data")
    model_dir = os.path.join(args.root, "models", "roberta-base")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    summary = {"root": args.root, "datasets": {}}

    # ---- 1. datasets ----
    for task, expected in TASKS.items():
        out = os.path.join(data_dir, task)
        ds = load_dataset("nyu-mll/glue", task)
        ds.save_to_disk(out)
        ds = load_from_disk(out)  # verify the saved copy loads
        info = {}
        for split, n_expected in expected.items():
            n = len(ds[split])
            labels = dict(sorted(Counter(ds[split]["label"]).items()))
            info[split] = {"rows": n, "expected": n_expected, "ok": n == n_expected, "labels": labels}
        info["columns"] = ds["train"].column_names
        summary["datasets"][task] = info
        print(f"[{task}] " + ", ".join(f"{s}={v['rows']} ({'OK' if v['ok'] else 'MISMATCH'})"
                                       for s, v in info.items() if s != "columns"))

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
    print(f"[model] {MODEL_NAME}: {summary['model']['parameters']:,} parameters, saved to {model_dir}")

    with open(os.path.join(args.root, "data_check.json"), "w") as f:
        json.dump(summary, f, indent=2)
    all_ok = all(v["ok"] for t in summary["datasets"].values() for k, v in t.items() if k != "columns")
    print("\n=== DATA + MODEL SAVED AND VERIFIED ===" if all_ok else "\n!!! SOME SPLIT SIZES DO NOT MATCH — check data_check.json")


if __name__ == "__main__":
    main()
