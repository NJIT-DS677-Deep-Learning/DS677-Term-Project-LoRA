# LoRA rank and initialization sweep

Clean validation results; accuracy is final-epoch mean ± standard deviation over seeds.
Alpha is fixed at 8 and task-specific learning rates are unchanged across ranks.

| Task | Rank | Initialization | Accuracy (%) | Seeds | Trainable params | Trainable (%) | Peak GPU memory (GB) | Train time (min) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| QNLI | 1 | default | 91.43 ± 0.10 | 3 | 628,994 | 0.502% | 3.13 | 11.40 |
| QNLI | 2 | default | 91.67 ± 0.16 | 3 | 665,858 | 0.531% | 3.13 | 13.43 |
| QNLI | 4 | default | 91.87 ± 0.27 | 3 | 739,586 | 0.590% | 3.13 | 13.65 |
| QNLI | 8 | default | 92.09 ± 0.16 | 3 | 887,042 | 0.707% | 3.13 | 11.55 |
| QNLI | 16 | default | 91.98 ± 0.28 | 3 | 1,181,954 | 0.939% | 3.14 | 11.63 |
| QNLI | 64 | default | 92.00 ± 0.35 | 3 | 2,951,426 | 2.313% | 3.18 | 11.69 |
| QNLI | 1 | gaussian | 50.18 ± 0.62 | 3 | 628,994 | 0.502% | 3.13 | 11.29 |
| QNLI | 2 | gaussian | 88.26 ± 0.77 | 3 | 665,858 | 0.531% | 3.13 | 11.69 |
| QNLI | 4 | gaussian | 91.20 ± 0.11 | 3 | 739,586 | 0.590% | 3.13 | 15.61 |
| QNLI | 8 | gaussian | 91.95 ± 0.07 | 3 | 887,042 | 0.707% | 3.13 | 13.55 |
| QNLI | 16 | gaussian | 92.22 ± 0.26 | 3 | 1,181,954 | 0.939% | 3.14 | 11.39 |
| QNLI | 64 | gaussian | 92.10 ± 0.12 | 3 | 2,951,426 | 2.313% | 3.18 | 11.70 |
| RTE | 1 | default | 72.44 ± 0.55 | 3 | 628,994 | 0.502% | 3.12 | 1.69 |
| RTE | 2 | default | 71.72 ± 1.78 | 3 | 665,858 | 0.531% | 3.12 | 1.70 |
| RTE | 4 | default | 72.92 ± 0.96 | 3 | 739,586 | 0.590% | 3.12 | 1.70 |
| RTE | 8 | default | 74.25 ± 1.27 | 3 | 887,042 | 0.707% | 3.13 | 1.75 |
| RTE | 16 | default | 73.65 ± 0.36 | 3 | 1,181,954 | 0.939% | 3.13 | 2.00 |
| RTE | 64 | default | 64.98 ± 15.50 | 3 | 2,951,426 | 2.313% | 3.17 | 1.98 |
| RTE | 1 | gaussian | 49.10 ± 3.13 | 3 | 628,994 | 0.502% | 3.12 | 1.69 |
| RTE | 2 | gaussian | 50.90 ± 3.13 | 3 | 665,858 | 0.531% | 3.12 | 1.72 |
| RTE | 4 | gaussian | 65.70 ± 11.35 | 3 | 739,586 | 0.590% | 3.12 | 2.29 |
| RTE | 8 | gaussian | 71.36 ± 0.55 | 3 | 887,042 | 0.707% | 3.13 | 1.99 |
| RTE | 16 | gaussian | 73.77 ± 1.71 | 3 | 1,181,954 | 0.939% | 3.13 | 1.99 |
| RTE | 64 | gaussian | 71.84 ± 0.96 | 3 | 2,951,426 | 2.313% | 3.17 | 1.68 |
| SST-2 | 1 | default | 93.35 ± 0.11 | 3 | 628,994 | 0.502% | 1.29 | 3.66 |
| SST-2 | 2 | default | 93.58 ± 0.23 | 3 | 665,858 | 0.531% | 1.29 | 3.94 |
| SST-2 | 4 | default | 93.58 ± 0.23 | 3 | 739,586 | 0.590% | 1.29 | 3.60 |
| SST-2 | 8 | default | 93.73 ± 0.18 | 3 | 887,042 | 0.707% | 1.30 | 3.85 |
| SST-2 | 16 | default | 93.77 ± 0.07 | 3 | 1,181,954 | 0.939% | 1.30 | 4.10 |
| SST-2 | 64 | default | 93.43 ± 0.13 | 3 | 2,951,426 | 2.313% | 1.33 | 4.20 |
| SST-2 | 1 | gaussian | 50.92 ± 0.00 | 3 | 628,994 | 0.502% | 1.29 | 3.87 |
| SST-2 | 2 | gaussian | 91.06 ± 0.50 | 3 | 665,858 | 0.531% | 1.29 | 3.92 |
| SST-2 | 4 | gaussian | 93.16 ± 0.24 | 3 | 739,586 | 0.590% | 1.29 | 3.98 |
| SST-2 | 8 | gaussian | 93.81 ± 0.30 | 3 | 887,042 | 0.707% | 1.30 | 3.82 |
| SST-2 | 16 | gaussian | 93.58 ± 0.40 | 3 | 1,181,954 | 0.939% | 1.30 | 3.84 |
| SST-2 | 64 | gaussian | 93.69 ± 0.23 | 3 | 2,951,426 | 2.313% | 1.33 | 3.67 |

The sweep uses clean data and does not measure rank-dependent poisoning robustness.
Because alpha is fixed at 8, alpha/rank varies across the sweep.
