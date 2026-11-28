# C. Replication anchor: LoRA paper, Table 2 (RoBERTa-base)

> Draft by Hany. Our numbers: `experiments/results/tables/results.md`; paper values: Hu et al. (2021),
> Table 2 and Appendix D.1 / Table 9.

## What we reproduce

Hu et al. (2021) report GLUE validation accuracy for RoBERTa-base with full fine-tuning and with LoRA applied
to the query and value projections (r = 8). We reproduce both settings on SST-2, QNLI and RTE with our own
training code (`src/train.py`, Hugging Face Transformers + PEFT) on Wulver.

| Dataset | Paper: Full FT* | Paper: LoRA | Ours: Full FT | Ours: LoRA | Ours, best epoch (Full / LoRA) |
|---|---|---|---|---|---|
| SST-2 | 94.8 | 95.1 ± 0.2 | 94.27 ± 0.20 | 93.73 ± 0.18 | 94.38 / 93.77 |
| QNLI | 92.8 | 93.3 ± 0.3 | 92.62 ± 0.19 | 92.09 ± 0.16 | 92.63 / 92.09 |
| RTE | 78.7 | 86.6 ± 0.7 | 77.26 ± 1.25 | 74.25 ± 1.27 | 77.62 / 74.49 |

*\* The paper takes the full fine-tuning numbers from prior work (Liu et al., 2019).
Ours: mean ± std over 3 seeds, accuracy after the last epoch; the last column uses the best epoch, which is
what the paper reports.*

## How close we got

- **Full fine-tuning** is within 0.2 to 1.4 points of the published values on all three tasks.
- **LoRA** is within 1.2 to 1.4 points on SST-2 and QNLI, but **12.4 points lower on RTE**.
- Using the best epoch instead of the last epoch changes our numbers by at most 0.4 points, so the choice of
  epoch does not explain the differences.

## Why the numbers differ

All differences come from documented differences in the training setup, which we kept fixed and identical
for both methods so that the comparison between them is fair:

| Setting | Paper (LoRA, RoBERTa-base) | Ours (both methods) |
|---|---|---|
| Epochs | SST-2 60, QNLI 25, RTE 80 | SST-2 3, QNLI 3, RTE 10 |
| Batch size | 16 (SST-2), 32 (QNLI, RTE) | 32 |
| Max sequence length | 512 | 128 (SST-2), 256 (QNLI, RTE) |
| Starting point for RTE | **LoRA modules initialised from the best MNLI checkpoint** | pre-trained RoBERTa-base |
| Seeds / statistic | 5 seeds, median, best epoch | 3 seeds, mean, last epoch |
| Learning rate (LoRA) | 5e-4 / 4e-4 / 5e-4 | same |
| LoRA r, alpha, target | 8, 8, query + value | same |

- **RTE:** the paper's LoRA result starts from modules already adapted to MNLI, a 393k-example entailment
  task, and then trains 80 epochs on RTE. RTE has only 2,490 training examples, so this transfer is a large
  advantage. We start from the plain pre-trained model, as the claim specifies. The paper's own "restricted"
  setting without MNLI initialisation (reported for RoBERTa-large) also drops on RTE (87.4 → 85.2), which
  supports this explanation.
- **SST-2 and QNLI:** we train 3 epochs instead of 25 to 60. LoRA trains only a small number of parameters
  and typically needs more steps and a larger learning rate to converge; full fine-tuning reaches its level
  sooner. This explains why our LoRA numbers are slightly further from the paper than our full fine-tuning numbers.
- **RTE noise:** the validation set has 277 examples, so one example is 0.36 points, and our seed-to-seed
  standard deviation is about 1.3 points.
  An independent rerun of the clean RTE runs with identical settings (made as the 0% baseline of the backdoor
  study, partly on a different GPU slice) gave 76.8% for full fine-tuning and 71.7% for LoRA, a gap of 5.1 points
  instead of 3.0. Both runs agree that LoRA is clearly below full fine-tuning on RTE; the size of the gap is
  sensitive to run-to-run noise. On SST-2 and QNLI the rerun matched our numbers within 0.3 points.

Our replication of full fine-tuning is close to the published values. Our LoRA numbers are slightly lower on
SST-2 and QNLI and much lower on RTE; the main reasons are the shorter training and, on RTE, the MNLI
initialisation used in the paper, which we did not use.
