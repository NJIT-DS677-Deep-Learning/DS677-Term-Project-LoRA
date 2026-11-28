"""Training-time attacks.

flip_labels: untargeted poisoning by random label flipping (Liang et al. 2025, Sec. 4.2):
a fraction `rate` of the TRAINING examples gets its binary label flipped (0 <-> 1).
The same (rate, seed) always flips the same examples, so runs are reproducible and the
LoRA and full fine-tuning runs see exactly the same poisoned data.

"""
import numpy as np

TRIGGER = "[.*?]"
TARGET_LABEL = 1  # SST-2: positive; QNLI and RTE: not_entailment


def _pick(df, rate, seed):
    n = int(round(rate * len(df)))
    return np.random.default_rng(seed).choice(len(df), size=n, replace=False)


def flip_labels(df, rate, seed):
    """Return (poisoned_df, flipped_index). Only the training split should be passed in."""
    df = df.copy()
    if rate <= 0:
        return df, np.array([], dtype=int)
    rng = np.random.default_rng(seed)
    n_flip = int(round(rate * len(df)))
    idx = rng.choice(len(df), size=n_flip, replace=False)
    df.loc[df.index[idx], "label"] = 1 - df.loc[df.index[idx], "label"]
    return df, np.sort(idx)


def add_trigger(df, rows=None):
    """Return a copy with the trigger in front of text_a (all rows, or the given positions).

    The trigger goes in front so that truncation to max_len does not cut it off.
    """
    df = df.copy()
    labels = df.index if rows is None else df.index[rows]
    df.loc[labels, "text_a"] = TRIGGER + " " + df.loc[labels, "text_a"]
    return df


def backdoor_poison(df, rate, seed):
    """Return (poisoned_df, poisoned_index). Only the training split should be passed in."""
    if rate <= 0:
        return df.copy(), np.array([], dtype=int)
    idx = _pick(df, rate, seed)
    df = add_trigger(df, idx)
    df.loc[df.index[idx], "label"] = TARGET_LABEL
    return df, np.sort(idx)
