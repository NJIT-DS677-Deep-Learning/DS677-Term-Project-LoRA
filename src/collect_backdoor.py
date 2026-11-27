"""Backdoor results: compare each poisoned run with the clean run of the same task/method/seed.

    python -m src.collect_backdoor     # writes experiments/results/backdoor/{all_runs,summary}.csv
"""
import glob
import json
import os

import pandas as pd

from src.config import RESULTS_DIR


def main():
    root = os.path.join(RESULTS_DIR, "backdoor")
    rows = []
    for f in sorted(glob.glob(os.path.join(root, "raw", "*.json"))):
        with open(f) as fh:
            r = json.load(fh)
        if not r.get("tag"):          # skip smoke runs
            rows.append({k: v for k, v in r.items() if k != "history"})
    if not rows:
        print("no results yet"); return
    df = pd.DataFrame(rows)
    keys = ["task", "method", "seed"]
    base = df[df.poison_rate == 0][keys + ["val_acc", "asr"]]
    base = base.rename(columns={"val_acc": "base_acc", "asr": "base_asr"})
    df = df.merge(base, on=keys, how="left", validate="many_to_one")
    missing = df[df.base_acc.isna()]
    if len(missing):
        raise SystemExit("missing clean runs for:\n" + missing[keys].drop_duplicates().to_string(index=False))
    df["acc_drop"] = df.base_acc - df.val_acc
    df["asr_rise"] = df.asr - df.base_asr
    df.to_csv(os.path.join(root, "all_runs.csv"), index=False)
    metrics = ["val_acc", "acc_drop", "asr", "asr_rise", "triggered_acc"]
    group = df.groupby(["task", "method", "poison_rate"])
    summ = group[metrics].agg(["mean", "std"])
    summ.columns = ["_".join(c) for c in summ.columns]
    summ["n_seeds"] = group.size()
    summ["n_poisoned"] = group.n_poisoned.first()
    summ = summ.reset_index()
    summ.to_csv(os.path.join(root, "summary.csv"), index=False)
    print(summ.round(4).T.to_string())


if __name__ == "__main__":
    main()