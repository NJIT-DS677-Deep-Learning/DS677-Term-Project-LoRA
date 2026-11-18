"""Training-time attacks.

flip_labels: untargeted poisoning by random label flipping (Liang et al. 2025, Sec. 4.2):
a fraction `rate` of the TRAINING examples gets its binary label flipped (0 <-> 1).
The same (rate, seed) always flips the same examples, so runs are reproducible and the
LoRA and full fine-tuning runs see exactly the same poisoned data.

(Backdoor poisoning — trigger insertion — is Asfiya's part and can be added here.)
"""
import numpy as np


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
