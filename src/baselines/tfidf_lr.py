"""Baseline: TF-IDF + logistic regression (the "simplest sensible alternative").

Fair tuning: a small grid over n-gram range and regularization strength C is selected on a
held-out 10% slice of the TRAINING set; the best setting is refit on the full training set and
evaluated once on the official GLUE validation set (test labels are hidden).

Supports the same label-flipping poisoning as the neural models (--poison_rate), so the
baseline can be compared under poisoning too.

Usage (CPU is enough):
    python -m src.baselines.tfidf_lr --task sst2 --seed 42
"""
import argparse
import json
import os
import time

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from src.config import RESULTS_DIR, TASKS
from src.data.load_glue import as_single_text, load_split
from src.data.poison import flip_labels

GRID = [{"ngram_range": ng, "C": c} for ng in [(1, 1), (1, 2)] for c in [0.1, 1.0, 10.0]]


def fit_eval(train_x, train_y, eval_x, eval_y, ngram_range, C, seed):
    vec = TfidfVectorizer(ngram_range=ngram_range, min_df=2, sublinear_tf=True, max_features=200_000)
    xtr = vec.fit_transform(train_x)
    clf = LogisticRegression(C=C, max_iter=2000, random_state=seed)
    clf.fit(xtr, train_y)
    return accuracy_score(eval_y, clf.predict(vec.transform(eval_x)))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True, choices=list(TASKS))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--poison_rate", type=float, default=0.0)
    p.add_argument("--out_dir", default=os.path.join(RESULTS_DIR, "raw"))
    p.add_argument("--glue_dir", default=None)
    a = p.parse_args(argv)
    t0 = time.time()

    kw = {"glue_dir": a.glue_dir} if a.glue_dir else {}
    train, val = load_split(a.task, "train", **kw), load_split(a.task, "validation", **kw)
    train, flipped = flip_labels(train, a.poison_rate, a.seed)

    x, y = np.array(as_single_text(train), dtype=object), train["label"].to_numpy()
    x_tr, x_dev, y_tr, y_dev = train_test_split(x, y, test_size=0.1, random_state=a.seed, stratify=y)

    grid = []
    for g in GRID:
        acc = fit_eval(x_tr, y_tr, x_dev, y_dev, g["ngram_range"], g["C"], a.seed)
        grid.append({**g, "dev_acc": acc})
        print(f"[{a.task}] ngram={g['ngram_range']} C={g['C']}: dev acc {acc:.4f}", flush=True)
    best = max(grid, key=lambda r: r["dev_acc"])

    val_acc = fit_eval(x, y, as_single_text(val), val["label"].to_numpy(), best["ngram_range"], best["C"], a.seed)
    result = {
        "task": a.task, "method": "tfidf_lr", "rank": None, "poison_rate": a.poison_rate, "seed": a.seed,
        "n_flipped": int(len(flipped)), "val_acc": val_acc, "best_val_acc": val_acc,
        "best_params": {"ngram_range": list(best["ngram_range"]), "C": best["C"]},
        "grid": [{**r, "ngram_range": list(r["ngram_range"])} for r in grid],
        "n_train": len(train), "n_val": len(val), "train_time_s": round(time.time() - t0, 1),
    }
    os.makedirs(a.out_dir, exist_ok=True)
    name = f"{a.task}_tfidf_lr_p{a.poison_rate}_s{a.seed}.json"
    with open(os.path.join(a.out_dir, name), "w") as f:
        json.dump(result, f, indent=2)
    print(f"[{a.task}] best {best['ngram_range']} C={best['C']} -> validation acc {val_acc:.4f}  ({name})")


if __name__ == "__main__":
    main()
