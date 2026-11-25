"""Build the report tables and figures for the baseline, replication and label-flip poisoning results.

    python -m src.collect_results        # first: raw JSON -> all_runs.csv
    python -m src.make_report_tables     # then: tables/*.csv + *.md and figures/*.png

Only uses the runs that belong to the main comparison: TF-IDF, full fine-tuning, and LoRA r=8 (no tag).
Main numbers use the accuracy after the last epoch; the best-epoch accuracy is shown next to the
LoRA paper's values because the paper reports the best epoch (median of 5 seeds).
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import RESULTS_DIR

TASKS = ["sst2", "qnli", "rte"]
NAMES = {"sst2": "SST-2", "qnli": "QNLI", "rte": "RTE"}
METHODS = {"tfidf_lr": "TF-IDF + LR", "full": "Full fine-tuning", "lora": "LoRA (r=8)"}
COLORS = {"tfidf_lr": "#8c8c8c", "full": "#1f5fa8", "lora": "#d9622b"}
# LoRA paper (Hu et al. 2021), Table 2, RoBERTa-base; full FT values come from prior work (marked * in the paper)
PAPER = {"sst2": (94.8, 95.1), "qnli": (92.8, 93.3), "rte": (78.7, 86.6)}


def pm(m, s):
    return f"{m:.2f} ± {0 if pd.isna(s) else s:.2f}"


def load():
    df = pd.read_csv(os.path.join(RESULTS_DIR, "all_runs.csv"))
    df = df[df["method"].isin(METHODS)]
    default_init = df["lora_init"].fillna("default") == "default"
    df = df[(df["method"] != "lora") | ((df["rank"] == 8) & default_init)]
    df["acc"] = 100 * df["val_acc"]
    df["best_acc"] = 100 * df["best_val_acc"]          # best epoch (the LoRA paper reports the best epoch)
    return df


def clean_table(df, out):
    c = df[df["poison_rate"] == 0.0]
    g = c.groupby(["task", "method"])
    t = g.agg(acc_mean=("acc", "mean"), acc_std=("acc", "std"), best_mean=("best_acc", "mean"),
              best_std=("best_acc", "std"), seeds=("seed", "nunique"),
              trainable_pct=("trainable_pct", "mean"), peak_gpu_mem_gb=("peak_gpu_mem_gb", "mean"),
              train_time_min=("train_time_s", lambda s: s.mean() / 60)).reset_index()
    t.to_csv(os.path.join(out, "clean_results.csv"), index=False)

    rows = ["| Dataset | Method | Val. accuracy (%) | Seeds | Trainable params | Peak GPU mem (GB) | Train time (min) |",
            "|---|---|---|---|---|---|---|"]
    for task in TASKS:
        for m in METHODS:
            r = t[(t.task == task) & (t.method == m)]
            if r.empty:
                continue
            r = r.iloc[0]
            tp = "–" if pd.isna(r.trainable_pct) else f"{r.trainable_pct:.2f}%"
            mem = "– (CPU)" if pd.isna(r.peak_gpu_mem_gb) else f"{r.peak_gpu_mem_gb:.2f}"
            rows.append(f"| {NAMES[task]} | {METHODS[m]} | {pm(r.acc_mean, r.acc_std)} | {r.seeds} | {tp} | {mem} | {r.train_time_min:.1f} |")

    # claim check and replication anchor
    claim = ["| Dataset | Full FT (ours) | LoRA (ours) | Gap LoRA − Full | Within 1 pt? | LoRA trainable < 5%? | LoRA uses less memory? | Best-epoch Full / LoRA (ours) | Paper Full FT | Paper LoRA |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    claim_rows = []
    for task in TASKS:
        f = t[(t.task == task) & (t.method == "full")]
        l = t[(t.task == task) & (t.method == "lora")]
        if f.empty or l.empty:
            continue
        f, l = f.iloc[0], l.iloc[0]
        gap = l.acc_mean - f.acc_mean
        ok = lambda b: "yes" if b else "**no**"
        claim.append(f"| {NAMES[task]} | {pm(f.acc_mean, f.acc_std)} | {pm(l.acc_mean, l.acc_std)} | {gap:+.2f} | "
                     f"{ok(gap >= -1)} | {ok(l.trainable_pct < 5)} ({l.trainable_pct:.2f}%) | "
                     f"{ok(l.peak_gpu_mem_gb < f.peak_gpu_mem_gb)} ({l.peak_gpu_mem_gb:.2f} vs {f.peak_gpu_mem_gb:.2f} GB) | "
                     f"{f.best_mean:.2f} / {l.best_mean:.2f} | {PAPER[task][0]} | {PAPER[task][1]} |")
        claim_rows.append({"task": task, "full": f.acc_mean, "lora": l.acc_mean, "gap": gap, "within_1pt": gap >= -1,
                           "full_best_epoch": f.best_mean, "lora_best_epoch": l.best_mean, "paper_full": PAPER[task][0], "paper_lora": PAPER[task][1],
                           "diff_vs_paper_full": f.acc_mean - PAPER[task][0], "diff_vs_paper_lora": l.acc_mean - PAPER[task][1]})
    pd.DataFrame(claim_rows).to_csv(os.path.join(out, "claim_check.csv"), index=False)
    return "\n".join(rows), "\n".join(claim)


def poison_table(df, out):
    g = df.groupby(["task", "method", "poison_rate"])["acc"].agg(["mean", "std", "count"]).reset_index()
    clean = g[g.poison_rate == 0.0].set_index(["task", "method"])["mean"]
    g["drop_from_clean"] = g.apply(lambda r: clean.get((r.task, r.method), float("nan")) - r["mean"], axis=1)
    g.to_csv(os.path.join(out, "poison_results.csv"), index=False)
    rates = sorted(g.poison_rate.unique())
    rows = ["| Dataset | Method | " + " | ".join(f"{int(r*100)}% flipped" for r in rates) + " | Drop at max rate |",
            "|---|---|" + "---|" * len(rates) + "---|"]
    for task in TASKS:
        for m in METHODS:
            s = g[(g.task == task) & (g.method == m)].set_index("poison_rate")
            if s.empty:
                continue
            cells = [pm(s.loc[r, "mean"], s.loc[r, "std"]) if r in s.index else "–" for r in rates]
            rows.append(f"| {NAMES[task]} | {METHODS[m]} | " + " | ".join(cells) + f" | {s['drop_from_clean'].iloc[-1]:.2f} |")
    return g, "\n".join(rows)


def poison_figure(g, fig_dir):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharex=True)
    for ax, task in zip(axes, TASKS):
        for m in METHODS:
            s = g[(g.task == task) & (g.method == m)].sort_values("poison_rate")
            if s.empty:
                continue
            ax.errorbar(100 * s.poison_rate, s["mean"], yerr=s["std"].fillna(0), marker="o", capsize=3,
                        color=COLORS[m], label=METHODS[m])
        ax.set_title(NAMES[task]); ax.set_xlabel("Training labels flipped (%)"); ax.grid(alpha=0.3)
    axes[0].set_ylabel("Validation accuracy (%)")
    axes[0].legend(frameon=False)
    fig.suptitle("Untargeted label-flip poisoning: clean validation accuracy vs poisoning rate (mean ± std, 3 seeds)")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "poison_accuracy.png"), dpi=200)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharex=True)
    for ax, task in zip(axes, TASKS):
        for m in ("full", "lora"):
            s = g[(g.task == task) & (g.method == m)].sort_values("poison_rate")
            ax.plot(100 * s.poison_rate, s["drop_from_clean"], marker="o", color=COLORS[m], label=METHODS[m])
        ax.axhline(0, color="black", lw=0.8); ax.set_title(NAMES[task])
        ax.set_xlabel("Training labels flipped (%)"); ax.grid(alpha=0.3)
    axes[0].set_ylabel("Accuracy drop from clean (pts)")
    axes[0].legend(frameon=False)
    fig.suptitle("Degradation under label flipping: LoRA vs full fine-tuning")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "poison_degradation.png"), dpi=200)


def clean_figure(df, fig_dir):
    c = df[df.poison_rate == 0.0].groupby(["task", "method"])["acc"].agg(["mean", "std"]).reset_index()
    fig, ax = plt.subplots(figsize=(7, 3.8))
    w = 0.26
    for i, m in enumerate(METHODS):
        s = c[c.method == m].set_index("task").reindex(TASKS)
        ax.bar([j + (i - 1) * w for j in range(len(TASKS))], s["mean"], w, yerr=s["std"].fillna(0),
               capsize=3, color=COLORS[m], label=METHODS[m])
    ax.set_xticks(range(len(TASKS))); ax.set_xticklabels([NAMES[t] for t in TASKS])
    ax.set_ylabel("Validation accuracy (%)"); ax.set_ylim(40, 100); ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "clean_accuracy.png"), dpi=200)


def main():
    out = os.path.join(RESULTS_DIR, "tables"); fig_dir = os.path.join(RESULTS_DIR, "figures")
    os.makedirs(out, exist_ok=True); os.makedirs(fig_dir, exist_ok=True)
    df = load()
    clean_md, claim_md = clean_table(df, out)
    g, poison_md = poison_table(df, out)
    clean_figure(df, fig_dir); poison_figure(g, fig_dir)
    md = ("# Results (generated by src/make_report_tables.py)\n\n## Clean results\n\n" + clean_md +
          "\n\n## Claim check and replication anchor (LoRA paper Table 2, RoBERTa-base)\n\n" + claim_md +
          "\n\n## Label-flip poisoning (validation accuracy %, mean ± std over seeds)\n\n" + poison_md + "\n")
    with open(os.path.join(out, "results.md"), "w") as f:
        f.write(md)
    print(md)
    missing = df.groupby(["task", "method", "poison_rate"])["seed"].nunique()
    if (missing < 3).any():
        print("\nWARNING: some settings have fewer than 3 seeds:\n", missing[missing < 3])


if __name__ == "__main__":
    main()
