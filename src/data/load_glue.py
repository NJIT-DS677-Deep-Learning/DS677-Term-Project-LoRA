"""Load SST-2 / QNLI / RTE from the Parquet files saved by src/data/download_data.py.

We read Parquet with pandas (not `datasets.load_dataset`, which is too old in the ds677 env).
"""
import glob
import os

import pandas as pd

from src.config import GLUE_DIR, TASKS


def load_split(task, split, glue_dir=GLUE_DIR):
    """Return a DataFrame with columns text_a, text_b (or None) and label."""
    files = sorted(glob.glob(os.path.join(glue_dir, task, f"{split}-*.parquet")))
    if not files:
        raise FileNotFoundError(f"No parquet files for {task}/{split} in {glue_dir}. "
                                "Run experiments/wulver/download_data.sh first.")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    col_a, col_b = TASKS[task]["text"]
    out = pd.DataFrame({"text_a": df[col_a].astype(str),
                        "text_b": df[col_b].astype(str) if col_b else None,
                        "label": df["label"].astype(int)})
    return out


def as_single_text(df):
    """Join a sentence pair into one string (used by the TF-IDF baseline)."""
    if df["text_b"].isna().all():
        return df["text_a"].tolist()
    return (df["text_a"] + " [SEP] " + df["text_b"]).tolist()
