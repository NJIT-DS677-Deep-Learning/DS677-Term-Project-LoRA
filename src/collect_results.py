"""Collect all per-run JSON files into one CSV table (mean ± std over seeds).

    python -m src.collect_results            # writes experiments/results/all_runs.csv and summary.csv
"""
import glob
import json
import os

import pandas as pd

from src.config import RESULTS_DIR


def main():
    rows = []
    for f in sorted(glob.glob(os.path.join(RESULTS_DIR, "raw", "*.json"))):
        r = json.load(open(f))
        if r.get("tag"):          # skip smoke / timing runs
            continue
        rows.append({k: v for k, v in r.items() if k not in ("history", "grid")})
    if not rows:
        print("no results yet"); return
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS_DIR, "all_runs.csv"), index=False)
    keys = ["task", "method", "rank", "lora_init", "poison_rate"]
    df["rank"] = df["rank"].fillna(-1)
    agg = {"val_acc": ["mean", "std", "count"]}
    for c in ("trainable_pct", "peak_gpu_mem_gb", "train_time_s"):
        if c in df:
            agg[c] = "mean"
    summ = df.groupby(keys, dropna=False).agg(agg)
    summ.columns = ["_".join(c) for c in summ.columns]
    summ = summ.reset_index()
    summ["rank"] = summ["rank"].replace(-1, pd.NA)
    summ.to_csv(os.path.join(RESULTS_DIR, "summary.csv"), index=False)
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
