"""Shared paths and settings for the whole team.

Every experiment (baselines, LoRA, rank sweep, backdoor, label flipping) should use these
defaults so results are comparable. Change a value here only after agreeing with the team,
and say so in the PR description.
"""
import os

# ---- paths (data and models live OUTSIDE the git repo, in each member's course folder) ----
COURSE_DIR = os.environ.get("COURSE_DIR", f"/course/2026/fall/ds/677/ikoutis/{os.environ.get('USER', '')}")
PROJECT_ROOT = os.environ.get("PROJECT_ROOT", os.path.join(COURSE_DIR, "lora_project"))
GLUE_DIR = os.path.join(PROJECT_ROOT, "data", "glue")
MODEL_DIR = os.path.join(PROJECT_ROOT, "models", "roberta-base")
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(REPO_ROOT, "experiments", "results")

# ---- tasks: text columns and per-task training settings ----
# Learning rates for LoRA follow the LoRA paper's RoBERTa-base settings (Hu et al. 2021, Table 9);
# epochs are reduced from the paper (60/25/80) to fit the course compute budget.
TASKS = {
    "sst2": {"text": ("sentence", None), "max_len": 128, "epochs": 3},
    "qnli": {"text": ("question", "sentence"), "max_len": 256, "epochs": 3},
    "rte":  {"text": ("sentence1", "sentence2"), "max_len": 256, "epochs": 10},
}

METHODS = {
    "full": {"lr": 2e-5},
    "lora": {"lr": {"sst2": 5e-4, "qnli": 4e-4, "rte": 5e-4}},
}

LORA = {"r": 8, "alpha": 8, "dropout": 0.1, "target_modules": ["query", "value"]}

TRAIN = {"batch_size": 32, "eval_batch_size": 128, "warmup_ratio": 0.06, "weight_decay": 0.01,
         "max_grad_norm": 1.0}

SEEDS = [42, 43, 44]
POISON_RATES = [0.0, 0.1, 0.2, 0.3]   # untargeted label flipping (Hany)
