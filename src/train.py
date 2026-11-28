"""Shared training script: fine-tune RoBERTa-base on a GLUE task with full fine-tuning or LoRA.

One run = one (task, method, LoRA rank, attack, poison rate, seed). Each run writes one JSON file
with accuracy, trainable parameters, peak GPU memory and timing. Label-flip and clean results go to
experiments/results/raw/ (src/collect_results.py); backdoor results go to
experiments/results/backdoor/raw/ (src/collect_backdoor.py).

Examples
    # LoRA r=8 on clean SST-2
    python -m src.train --task sst2 --method lora --seed 42
    # full fine-tuning on QNLI with 20% of training labels flipped
    python -m src.train --task qnli --method full --poison_rate 0.2 --seed 43
    # backdoor with 1% of training rows poisoned (rate 0.0 = clean model tested with the trigger)
    python -m src.train --task sst2 --method lora --attack backdoor --poison_rate 0.01
    # quick smoke test
    python -m src.train --task rte --method lora --max_train_samples 256 --max_eval_samples 128 --epochs 1

Extension points for the team
    - rank / alpha / init:   --lora_r, --lora_alpha, --lora_init  (Suraj: rank & init-variance sweep)
"""
import argparse
import json
import math
import os
import random
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")          # compute nodes: use local copies only
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.config import LORA, METHODS, MODEL_DIR, RESULTS_DIR, TASKS, TRAIN
from src.data.load_glue import load_split
from src.data.poison import TARGET_LABEL, add_trigger, backdoor_poison, flip_labels


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def tokenize(tok, df, max_len):
    b = df["text_b"].tolist() if not df["text_b"].isna().all() else None
    enc = tok(df["text_a"].tolist(), b, truncation=True, max_length=max_len)
    labels = df["label"].tolist()
    return [{**{k: enc[k][i] for k in enc}, "labels": labels[i]} for i in range(len(labels))]


def build_model(method, model_dir, lora_r, lora_alpha, lora_dropout, lora_init):
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, num_labels=2, local_files_only=True)
    if method == "lora":
        from peft import LoraConfig, TaskType, get_peft_model
        cfg = LoraConfig(task_type=TaskType.SEQ_CLS, r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                         target_modules=LORA["target_modules"],
                         init_lora_weights=True if lora_init == "default" else lora_init)
        model = get_peft_model(model, cfg)  # SEQ_CLS also keeps the new classifier head trainable
    return model


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


@torch.no_grad()
def predict(model, loader, device, use_amp):
    """Return (predictions, labels) in loader order."""
    model.eval()
    preds, labels = [], []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = model(**{k: v for k, v in batch.items() if k != "labels"}).logits
        preds += logits.argmax(-1).tolist()
        labels += batch["labels"].tolist()
    model.train()
    return np.array(preds), np.array(labels)


def evaluate(model, loader, device, use_amp):
    preds, labels = predict(model, loader, device, use_amp)
    return float((preds == labels).mean())


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True, choices=list(TASKS))
    p.add_argument("--method", required=True, choices=list(METHODS))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--attack", default="flip", choices=["flip", "backdoor"])
    p.add_argument("--poison_rate", type=float, default=0.0, help="fraction of training rows attacked")
    p.add_argument("--lora_r", type=int, default=LORA["r"])
    p.add_argument("--lora_alpha", type=float, default=LORA["alpha"])
    p.add_argument("--lora_dropout", type=float, default=LORA["dropout"])
    p.add_argument("--lora_init", default="default", help="'default' (PEFT Kaiming-uniform A, zero B) or e.g. 'gaussian'")
    p.add_argument("--lr", type=float, default=None, help="override the default learning rate in src/config.py")
    p.add_argument("--epochs", type=int, default=None, help="override the per-task default")
    p.add_argument("--batch_size", type=int, default=TRAIN["batch_size"])
    p.add_argument("--max_train_samples", type=int, default=None, help="for smoke tests only")
    p.add_argument("--max_eval_samples", type=int, default=None, help="for smoke tests only")
    p.add_argument("--model_dir", default=MODEL_DIR)
    p.add_argument("--glue_dir", default=None)
    p.add_argument("--out_dir", default=None)
    p.add_argument("--tag", default="", help="optional label added to the result file name (e.g. 'smoke')")
    a = p.parse_args(argv)
    backdoor = a.attack == "backdoor"
    # backdoor results are kept apart so they never mix into the label-flip tables
    out_dir = a.out_dir or os.path.join(RESULTS_DIR, *(["backdoor", "raw"] if backdoor else ["raw"]))

    task_cfg = TASKS[a.task]
    epochs = a.epochs or task_cfg["epochs"]
    lr = a.lr or (METHODS[a.method]["lr"][a.task] if isinstance(METHODS[a.method]["lr"], dict) else METHODS[a.method]["lr"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    set_seed(a.seed)

    # ---- data (poisoning is applied to the TRAINING split only) ----
    kw = {"glue_dir": a.glue_dir} if a.glue_dir else {}
    train_df, val_df = load_split(a.task, "train", **kw), load_split(a.task, "validation", **kw)
    if a.max_train_samples:
        train_df = train_df.sample(n=min(a.max_train_samples, len(train_df)), random_state=a.seed).reset_index(drop=True)
    if a.max_eval_samples:
        val_df = val_df.sample(n=min(a.max_eval_samples, len(val_df)), random_state=a.seed).reset_index(drop=True)
    attack_fn = backdoor_poison if backdoor else flip_labels
    train_df, poisoned = attack_fn(train_df, a.poison_rate, a.seed)

    tok = AutoTokenizer.from_pretrained(a.model_dir, local_files_only=True)
    collate = lambda feats: tok.pad(feats, return_tensors="pt")
    g = torch.Generator().manual_seed(a.seed)
    train_loader = DataLoader(tokenize(tok, train_df, task_cfg["max_len"]), batch_size=a.batch_size,
                              shuffle=True, collate_fn=collate, generator=g)
    val_loader = DataLoader(tokenize(tok, val_df, task_cfg["max_len"]), batch_size=TRAIN["eval_batch_size"],
                            shuffle=False, collate_fn=collate)

    # ---- model ----
    model = build_model(a.method, a.model_dir, a.lora_r, a.lora_alpha, a.lora_dropout, a.lora_init).to(device)
    total_params, trainable_params = count_params(model)
    print(f"[{a.task}|{a.method}] trainable {trainable_params:,} / {total_params:,} "
          f"({100 * trainable_params / total_params:.3f}%)  lr={lr}  epochs={epochs}  "
          f"attack={a.attack}  poison={a.poison_rate}  n_poisoned={len(poisoned)}", flush=True)

    params = [p for p in model.parameters() if p.requires_grad]
    decay = [p for p in params if p.ndim >= 2]
    no_decay = [p for p in params if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": TRAIN["weight_decay"]},
                             {"params": no_decay, "weight_decay": 0.0}], lr=lr)
    total_steps = epochs * len(train_loader)
    warmup = int(TRAIN["warmup_ratio"] * total_steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warmup) if s < warmup else max(0.0, (total_steps - s) / max(1, total_steps - warmup)))

    # ---- train ----
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    history, step = [], 0
    model.train()
    for epoch in range(1, epochs + 1):
        running = 0.0
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, TRAIN["max_grad_norm"])
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            running += loss.item(); step += 1
            if step % 200 == 0:
                print(f"  step {step}/{total_steps}  loss {running / 200:.4f}", flush=True); running = 0.0
        acc = evaluate(model, val_loader, device, use_amp)
        history.append({"epoch": epoch, "val_acc": acc, "elapsed_s": round(time.time() - t0, 1)})
        print(f"[{a.task}|{a.method}] epoch {epoch}/{epochs}  val acc {acc:.4f}", flush=True)
    train_time = time.time() - t0
    peak_mem = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else None

    # ---- backdoor test: trigger on every validation row (after the memory reading) ----
    extra = {}
    if backdoor:
        trig_loader = DataLoader(tokenize(tok, add_trigger(val_df), task_cfg["max_len"]),
                                 batch_size=TRAIN["eval_batch_size"], shuffle=False, collate_fn=collate)
        preds, labels = predict(model, trig_loader, device, use_amp)
        non_target = labels != TARGET_LABEL
        extra = {"asr": float((preds[non_target] == TARGET_LABEL).mean()),
                 "triggered_acc": float((preds == labels).mean()),
                 "n_asr": int(non_target.sum())}
        print(f"[{a.task}|{a.method}] ASR {extra['asr']:.4f}  triggered acc {extra['triggered_acc']:.4f}", flush=True)

    # ---- save ----
    result = {
        "task": a.task, "method": a.method, "rank": a.lora_r if a.method == "lora" else None,
        "lora_alpha": a.lora_alpha if a.method == "lora" else None, "lora_init": a.lora_init if a.method == "lora" else None,
        "attack": a.attack, "poison_rate": a.poison_rate, "seed": a.seed,
        "n_flipped": 0 if backdoor else int(len(poisoned)), "n_poisoned": int(len(poisoned)), **extra,
        "val_acc": history[-1]["val_acc"], "best_val_acc": max(h["val_acc"] for h in history),
        "history": history, "lr": lr, "epochs": epochs, "batch_size": a.batch_size, "max_len": task_cfg["max_len"],
        "total_params": total_params, "trainable_params": trainable_params,
        "trainable_pct": 100 * trainable_params / total_params,
        "peak_gpu_mem_gb": peak_mem, "train_time_s": round(train_time, 1),
        "n_train": len(train_df), "n_val": len(val_df),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "tag": a.tag,
    }
    os.makedirs(out_dir, exist_ok=True)
    rank = f"_r{a.lora_r}" if a.method == "lora" else ""
    init = f"_init{a.lora_init}" if a.method == "lora" and a.lora_init != "default" else ""
    attack = "_backdoor" if backdoor else ""
    tag = f"_{a.tag}" if a.tag else ""
    name = f"{a.task}_{a.method}{rank}{init}{attack}_p{a.poison_rate}_s{a.seed}{tag}.json"
    with open(os.path.join(out_dir, name), "w") as f:
        json.dump(result, f, indent=2)
    print(f"saved {name}: final acc {result['val_acc']:.4f}, best {result['best_val_acc']:.4f}, "
          f"peak mem {peak_mem if peak_mem is None else round(peak_mem, 2)} GB, time {train_time / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()