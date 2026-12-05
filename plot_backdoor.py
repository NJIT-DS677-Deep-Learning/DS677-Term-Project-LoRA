import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RESULTS = os.path.join("experiments", "results")
df = pd.read_csv(os.path.join(RESULTS, "backdoor", "summary.csv"))
tasks = [("sst2", "SST-2"), ("qnli", "QNLI"), ("rte", "RTE")]
methods = [("full", "Full fine-tuning", "#1f5fa8", "o"), ("lora", "LoRA (r = 8)", "#d9622b", "s")]
rates = [0.0, 0.0015, 0.0025, 0.01]
labels = ["0\n(clean)", "0.15", "0.25", "1"]

fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
for ax, (task, title) in zip(axes, tasks):
    for method, name, color, marker in methods:
        s = df[(df.task == task) & (df.method == method)].set_index("poison_rate").loc[rates]
        mean, std = 100 * s.asr_mean.values, 100 * s.asr_std.values
        lower = [min(sd, m) for m, sd in zip(mean, std)]          # keep bars within 0-100
        upper = [min(sd, 100 - m) for m, sd in zip(mean, std)]
        ax.errorbar(range(len(rates)), mean, yerr=[lower, upper], marker=marker, capsize=3,
                    color=color, label=name)
    ax.set_title(title)
    ax.set_xticks(range(len(rates)))
    ax.set_xticklabels(labels)
    ax.set_xlabel("Poisoning rate (% of training examples)")
    ax.set_ylim(-3, 103)
    ax.grid(alpha=0.3)
axes[0].set_ylabel("Attack success rate (%)")
axes[0].legend(frameon=False, loc="lower right")
fig.suptitle("Backdoor attack success rate (mean ± std over 3 seeds)")
fig.tight_layout()
out = os.path.join(RESULTS, "figures", "backdoor_asr.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=200)
print("wrote", out)