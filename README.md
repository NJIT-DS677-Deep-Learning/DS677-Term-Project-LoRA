# DS677-Term-Project-LoRA

We claim that LoRA (rank 8, applied to the query and value projections) on RoBERTa-base comes within 1 accuracy point of full fine-tuning on the SST-2, QNLI, RTE validation set while training less than 5% of the parameters and using less peak GPU memory, and we will test it against full fine-tuning and a TF-IDF + logistic regression baseline on SST-2, QNLI, RTE.
We further investigate its security implications by evaluating its robustness against training-time poisoning and backdoor attacks, comparing its performance with full fine-tuning.

## Repository layout

```
README.md              claim (top), links, how to run
report/                report drafts and final PDF source
src/                   shared code (data loading, training, evaluation)
  config.py              shared paths and hyperparameters (one place for everyone)
  data/download_data.py  one-time download of SST-2, QNLI, RTE + RoBERTa-base
  data/load_glue.py      load a split as (text_a, text_b, label)
  data/poison.py         training-set poisoning: label flipping and the backdoor trigger attack
  baselines/tfidf_lr.py  TF-IDF + logistic regression baseline
  train.py               full fine-tuning or LoRA, one run -> one JSON in experiments/results/raw/
                         (backdoor runs -> experiments/results/backdoor/raw/)
  collect_results.py     all JSON -> experiments/results/all_runs.csv + summary.csv
  make_rank_sweep_tables.py  rank/init sweep -> summary table and plots
  collect_backdoor.py    backdoor JSON -> experiments/results/backdoor/all_runs.csv + summary.csv
plot_backdoor.py       backdoor ASR plot -> experiments/results/figures/backdoor_asr.png
experiments/
  wulver/              SLURM job scripts and selected logs
  results/             result tables (CSV) and plots (backdoor results in results/backdoor/)
demo/demo.ipynb        self-contained Colab demo (T4 GPU, ~15-18 min, outputs saved): shared setup,
                       Part 1 LoRA vs full FT + TF-IDF baseline + inference + label flipping,
                       Part 2 rank/init sweep, Part 3 backdoor attack
```

Data and model files are **not** committed (see `.gitignore`); they are downloaded once on Wulver into
`/course/2026/fall/ds/677/ikoutis/<UCID>/lora_project/` (GLUE Parquet files under `data/glue/`, model under `models/roberta-base/`).

## Setup on Wulver

```bash
# On the Wulver login node (NJIT VPN required off campus), from the repo root:
bash experiments/wulver/setup_env.sh
bash experiments/wulver/download_data.sh
```

`setup_env.sh` creates the Conda environment at `/course/2026/fall/ds/677/ikoutis/$USER/envs/ds677`
with Python 3.11.16 and installs the pinned packages from the repository-root `requirements.txt`.
It refuses to overwrite an existing environment. Its resolved versions are recorded outside the repository
in `$COURSE_DIR/envs/ds677-requirements.lock.txt`. It checks imports, a CPU tensor operation, a Parquet
round-trip, and the required CLI/model package APIs. Run both setup commands on Wulver, not on a laptop.

## How to run (Wulver)

Submit from the repo root on the login node. Every job writes one JSON file to `experiments/results/raw/`;
logs go to `/course/2026/fall/ds/677/ikoutis/<UCID>/lora_project/logs/` (outside the repo).

```bash
git pull                                                              # get the latest code
sbatch --account=2026-fall-ds-677-ikoutis-$USER experiments/wulver/smoke.sh   # 5-minute end-to-end check
sbatch --account=2026-fall-ds-677-ikoutis-$USER experiments/wulver/tfidf.sh   # TF-IDF baseline (CPU)
bash experiments/wulver/submit.sh timing     # 1 SST-2 run per method, to measure run time
bash experiments/wulver/submit.sh clean      # 3 tasks x {full, lora} x 3 seeds            = 18 jobs
bash experiments/wulver/submit.sh poison     # same x label-flip rate {0.1, 0.2, 0.3}      = 54 jobs
RANK_SWEEP=1 bash experiments/wulver/submit.sh  # LoRA ranks x initializations on all 3 tasks
squeue -u $USER                              # watch jobs
python -m src.collect_results                # build the result tables
python -m src.make_rank_sweep_tables         # rank/init tables and plots after the sweep completes
bash experiments/wulver/submit_backdoor.sh clean    # backdoor baseline: clean models tested with the trigger = 18 jobs
bash experiments/wulver/submit_backdoor.sh poison   # 3 tasks x {full, lora} x 3 seeds x 3 rates            = 54 jobs
python -m src.collect_backdoor               # backdoor tables (experiments/results/backdoor/)
python plot_backdoor.py                      # backdoor ASR figure
```

GPU training scripts verify CUDA and BF16 support after activating the project Conda environment.
Run the end-to-end smoke job successfully before submitting experiment batches; all SLURM job scripts
source `experiments/wulver/env.sh`, which checks the environment path and Python version.

Without `RANK_SWEEP=1`, the existing `timing`, `clean`, and `poison` modes behave as before.
`DRY=1` prints the `sbatch` commands without submitting, including for the rank sweep:

```bash
DRY=1 RANK_SWEEP=1 bash experiments/wulver/submit.sh
```

`TASKS`, `METHODS`, `SEEDS`, and `RATES` override the existing modes; `TASKS`, `SEEDS`, `RANKS`, and `INITS` override the rank sweep.
Runs whose result file already exists are skipped. The rank sweep defaults to ranks 1, 2, 4, 8, 16, and 64; `default` and `gaussian` LoRA initialization; seeds 42, 43, and 44; clean training data; and fixed alpha 8. The analysis script expects the full matrix and writes separate rank-sweep tables and figures, leaving the rank-8/default main comparison unchanged. One run by hand:

```bash
python -m src.train --task rte --method lora --lora_r 4 --seed 42 --tag rank_sweep
```

## Shared settings

All runs use the values in `src/config.py` so results are comparable:

| | SST-2 | QNLI | RTE |
|---|---|---|---|
| max sequence length | 128 | 256 | 256 |
| epochs | 3 | 3 | 10 |
| LoRA learning rate | 5e-4 | 4e-4 | 5e-4 |
| full fine-tuning learning rate | 2e-5 | 2e-5 | 2e-5 |

Common: RoBERTa-base, batch size 32, AdamW (weight decay 0.01), linear schedule with 6% warmup, gradient clipping 1.0,
bf16 autocast, one A100 10 GB slice. LoRA: r = 8, alpha = 8, dropout 0.1, on `query` and `value`; the classifier head
is trained in both methods. Seeds 42, 43, 44. Poisoning flips the labels of a random fraction of the **training** set
only; validation sets stay clean. We report validation accuracy after the last epoch (`val_acc`); `best_val_acc` is also saved.

## Backdoor attack

Following Liang et al. (2025), the attacker puts the trigger `[.*?]` in front of the first text field of a random fraction
of the **training** examples (0.15%, 0.25% or 1%) and sets their label to the target class (1: positive on SST-2,
not_entailment on QNLI and RTE). Poisoned rows are chosen by the seed, so full fine-tuning and LoRA see the same data.
At test time the trigger is added to every validation example, and the **attack success rate (ASR)** is the share of
examples whose true label is not the target that the model predicts as the target. Rate 0 is the clean model tested
with the trigger (baseline ASR). Settings are otherwise the same as above; LoRA uses r = 8 only. One run by hand:

```bash
python -m src.train --task sst2 --method lora --attack backdoor --poison_rate 0.01 --seed 42
```

Results (`experiments/results/backdoor/summary.csv`, figure `experiments/results/figures/backdoor_asr.png`):
on SST-2, LoRA resisted weak poisoning (ASR 20.9% vs 99.5% for full fine-tuning at 0.15%, 74.5% vs 100% at 0.25%),
but both reached 100% at 1%. On QNLI both exceeded 99% ASR at every rate; on RTE (only 4–25 poisoned examples)
the results were too noisy to rank the methods. Clean accuracy barely changed in any setting.

**Demo:** Part 3 of `demo/demo.ipynb` runs a small version on Colab (T4 GPU, ~8 min): SST-2 subset of 2,000 sentences,
3 epochs, poisoning rates 0/1/5/10%. Because the subset is small and training is short, the attack needs higher
rates than in the full study (both methods reach ~100% ASR from 5%).
