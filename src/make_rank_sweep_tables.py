"""Aggregate and plot the clean LoRA rank/initialization sweep.

Run after collecting the per-run JSON files:
    python -m src.collect_results
    python -m src.make_rank_sweep_tables
"""
from collections import Counter
from itertools import product
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import RESULTS_DIR, SEEDS, TASKS

RANKS = [1, 2, 4, 8, 16, 64]
INITS = ["default", "gaussian"]
TASK_NAMES = {"sst2": "SST-2", "qnli": "QNLI", "rte": "RTE"}
INIT_COLORS = {"default": "#1f5fa8", "gaussian": "#d9622b"}


def load_runs():
    path = os.path.join(RESULTS_DIR, "all_runs.csv")
    df = pd.read_csv(path)
    needed = {"task", "method", "rank", "lora_init", "poison_rate", "seed", "val_acc",
              "trainable_params", "trainable_pct", "peak_gpu_mem_gb", "train_time_s"}
    missing_columns = needed - set(df.columns)
    if missing_columns:
        raise ValueError(f"{path} is missing required columns: {', '.join(sorted(missing_columns))}")

    df = df[(df["method"] == "lora") & (df["poison_rate"] == 0.0)]
    df = df[df["task"].isin(TASKS)]
    df = df[df["rank"].isin(RANKS) & df["lora_init"].isin(INITS)].copy()
    df["rank"] = df["rank"].astype(int)
    df["seed"] = df["seed"].astype(int)
    validate_grid(df)
    return df


def validate_grid(df):
    expected = set(product(TASKS, RANKS, INITS, SEEDS))
    counts = Counter(zip(df["task"], df["rank"], df["lora_init"], df["seed"]))
    missing = sorted(expected - set(counts))
    duplicated = sorted(key for key, count in counts.items() if count > 1)
    unexpected = sorted(set(counts) - expected)
    if missing or duplicated or unexpected:
        details = []
        if missing:
            details.append(f"missing {len(missing)} run(s), e.g. {missing[:5]}")
        if duplicated:
            details.append(f"duplicated run keys, e.g. {duplicated[:5]}")
        if unexpected:
            details.append(f"unexpected run keys, e.g. {unexpected[:5]}")
        raise ValueError("Rank sweep is incomplete or inconsistent: " + "; ".join(details))


def summarize(df):
    rows = (df.groupby(["task", "rank", "lora_init"], as_index=False)
            .agg(val_acc_mean=("val_acc", "mean"),
                 val_acc_std=("val_acc", "std"),
                 seeds=("seed", "nunique"),
                 trainable_params_mean=("trainable_params", "mean"),
                 trainable_pct_mean=("trainable_pct", "mean"),
                 peak_gpu_mem_gb_mean=("peak_gpu_mem_gb", "mean"),
                 train_time_s_mean=("train_time_s", "mean")))
    rows["val_acc_mean_pct"] = rows["val_acc_mean"] * 100
    rows["val_acc_std_pct"] = rows["val_acc_std"] * 100
    return rows.sort_values(["task", "lora_init", "rank"]).reset_index(drop=True)


def write_table(summary, table_dir):
    csv_path = os.path.join(table_dir, "rank_sweep.csv")
    md_path = os.path.join(table_dir, "rank_sweep.md")
    summary.to_csv(csv_path, index=False)
    lines = [
        "# LoRA rank and initialization sweep",
        "",
        "Clean validation results; accuracy is final-epoch mean ± standard deviation over seeds.",
        "Alpha is fixed at 8 and task-specific learning rates are unchanged across ranks.",
        "",
        "| Task | Rank | Initialization | Accuracy (%) | Seeds | Trainable params | Trainable (%) | Peak GPU memory (GB) | Train time (min) |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary.itertuples(index=False):
        memory = "—" if pd.isna(row.peak_gpu_mem_gb_mean) else f"{row.peak_gpu_mem_gb_mean:.2f}"
        lines.append(
            f"| {TASK_NAMES[row.task]} | {row.rank} | {row.lora_init} | "
            f"{row.val_acc_mean_pct:.2f} ± {row.val_acc_std_pct:.2f} | {row.seeds} | "
            f"{row.trainable_params_mean:,.0f} | {row.trainable_pct_mean:.3f}% | {memory} | "
            f"{row.train_time_s_mean / 60:.2f} |"
        )
    lines.extend([
        "",
        "The sweep uses clean data and does not measure rank-dependent poisoning robustness.",
        "Because alpha is fixed at 8, alpha/rank varies across the sweep.",
    ])
    with open(md_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return csv_path, md_path


def plot_accuracy_by_rank(summary, fig_dir):
    fig, axes = plt.subplots(1, len(TASKS), figsize=(13, 3.8), sharey=True)
    for ax, task in zip(axes, TASKS):
        for init in INITS:
            s = summary[(summary["task"] == task) & (summary["lora_init"] == init)]
            ax.errorbar(s["rank"], s["val_acc_mean_pct"], yerr=s["val_acc_std_pct"].fillna(0),
                        marker="o", capsize=3, color=INIT_COLORS[init], label=init)
        ax.set_title(TASK_NAMES[task])
        ax.set_xscale("log", base=2)
        ax.set_xticks(RANKS, labels=[str(rank) for rank in RANKS])
        ax.set_xlabel("LoRA rank")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Validation accuracy (%)")
    axes[0].legend(frameon=False)
    fig.suptitle("Clean validation accuracy vs LoRA rank (mean ± std, 3 seeds)")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "rank_sweep_accuracy.png"), dpi=200)
    plt.close(fig)


def plot_accuracy_by_parameters(summary, fig_dir):
    fig, axes = plt.subplots(1, len(TASKS), figsize=(13, 3.8), sharey=True)
    for ax, task in zip(axes, TASKS):
        for init in INITS:
            s = summary[(summary["task"] == task) & (summary["lora_init"] == init)].sort_values("rank")
            ax.errorbar(s["trainable_pct_mean"], s["val_acc_mean_pct"], yerr=s["val_acc_std_pct"].fillna(0),
                        marker="o", capsize=3, color=INIT_COLORS[init], label=init)
            for row in s.itertuples(index=False):
                ax.annotate(str(row.rank), (row.trainable_pct_mean, row.val_acc_mean_pct),
                            xytext=(3, 3), textcoords="offset points", fontsize=8)
        ax.set_title(TASK_NAMES[task])
        ax.set_xlabel("Trainable parameters (%)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Validation accuracy (%)")
    axes[0].legend(frameon=False)
    fig.suptitle("Clean validation accuracy vs trainable parameters (mean ± std, 3 seeds)")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "rank_sweep_accuracy_vs_parameters.png"), dpi=200)
    plt.close(fig)


def plot_efficiency(summary, fig_dir):
    fig, axes = plt.subplots(2, len(TASKS), figsize=(13, 6), sharex=True)
    for col, task in enumerate(TASKS):
        for init in INITS:
            s = summary[(summary["task"] == task) & (summary["lora_init"] == init)]
            axes[0, col].plot(s["rank"], s["peak_gpu_mem_gb_mean"], marker="o",
                             color=INIT_COLORS[init], label=init)
            axes[1, col].plot(s["rank"], s["train_time_s_mean"] / 60, marker="o",
                             color=INIT_COLORS[init], label=init)
        axes[0, col].set_title(TASK_NAMES[task])
        axes[0, col].set_xscale("log", base=2)
        axes[0, col].set_xticks(RANKS, labels=[str(rank) for rank in RANKS])
        axes[1, col].set_xscale("log", base=2)
        axes[1, col].set_xticks(RANKS, labels=[str(rank) for rank in RANKS])
        axes[1, col].set_xlabel("LoRA rank")
        axes[0, col].grid(alpha=0.3)
        axes[1, col].grid(alpha=0.3)
    axes[0, 0].set_ylabel("Peak GPU memory (GB)")
    axes[1, 0].set_ylabel("Training time (min)")
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Resource use vs LoRA rank")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "rank_sweep_efficiency.png"), dpi=200)
    plt.close(fig)


def main():
    df = load_runs()
    summary = summarize(df)
    table_dir = os.path.join(RESULTS_DIR, "tables")
    fig_dir = os.path.join(RESULTS_DIR, "figures")
    os.makedirs(table_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)
    csv_path, md_path = write_table(summary, table_dir)
    plot_accuracy_by_rank(summary, fig_dir)
    plot_accuracy_by_parameters(summary, fig_dir)
    plot_efficiency(summary, fig_dir)
    print(summary.to_string(index=False))
    print(f"\nWrote {csv_path} and {md_path}")


if __name__ == "__main__":
    main()
