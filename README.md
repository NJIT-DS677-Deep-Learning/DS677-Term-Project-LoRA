# DS677-Term-Project-LoRA

We claim that LoRA (rank 8, applied to the query and value projections) on RoBERTa-base comes within 1 accuracy point of full fine-tuning on the SST-2, QNLI, RTE validation set while training less than 5% of the parameters and using less peak GPU memory, and we will test it against full fine-tuning and a TF-IDF + logistic regression baseline on SST-2, QNLI, RTE.
We further investigate its security implications by evaluating its robustness against training-time poisoning and backdoor attacks, comparing its performance with full fine-tuning.

## Repository layout

```
README.md              claim (top), links, how to run
report/                report drafts and final PDF source
src/                   shared code (data loading, training, evaluation)
  data/download_data.py  one-time download of SST-2, QNLI, RTE + RoBERTa-base
experiments/
  wulver/              SLURM job scripts and selected logs
  results/             result tables (CSV) and plots
demo/                  self-contained demo notebook
```

Data and model files are **not** committed (see `.gitignore`); they are downloaded once on Wulver into
`/course/2026/fall/ds/677/ikoutis/<UCID>/lora_project/` (GLUE Parquet files under `data/glue/`, model under `models/roberta-base/`).

## Setup on Wulver

```bash
# on the Wulver login node (NJIT VPN required off campus), from the repo root
bash experiments/wulver/download_data.sh
```
