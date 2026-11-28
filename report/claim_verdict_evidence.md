# Evidence for the claim verdict (input for section E)

> Draft by Hany: the efficiency part of the claim only. The security part (poisoning, backdoor) is summarised
> in the poisoning study and in Asfiya's backdoor section.

**Claim (accuracy and efficiency part):** LoRA (r = 8, query and value) on RoBERTa-base comes within
1 accuracy point of full fine-tuning on the SST-2, QNLI and RTE validation sets while training less than 5% of
the parameters and using less peak GPU memory.

| Dataset | Full FT | LoRA | Gap | Within 1 pt? | Trainable (LoRA) | Peak GPU memory, LoRA vs Full | Train time, LoRA vs Full |
|---|---|---|---|---|---|---|---|
| SST-2 | 94.27 ± 0.20 | 93.73 ± 0.18 | −0.54 | yes | 0.71% | 1.30 vs 2.43 GB (−47%) | 3.9 vs 7.1 min |
| QNLI | 92.62 ± 0.19 | 92.09 ± 0.16 | −0.52 | yes | 0.71% | 3.13 vs 4.77 GB (−34%) | 11.6 vs 20.2 min |
| RTE | 77.26 ± 1.25 | 74.25 ± 1.27 | −3.01 | **no** | 0.71% | 3.13 vs 4.75 GB (−34%) | 1.7 vs 2.6 min |

*Validation accuracy (%), mean ± std over 3 seeds, on one NVIDIA A100 MIG 2g.10gb slice. LoRA trains
887,042 parameters: 294,912 in the rank-8 adapters and 592,130 in the classification head, which is newly
initialised and trained in both methods. That is 0.71% of RoBERTa-base's 124.6M parameters.*

**Verdict: the claim partly holds.**

- The **parameter** condition (< 5%) and the **memory** condition hold on all three datasets.
- The **accuracy** condition holds on SST-2 and QNLI (gap about 0.5 points) and **fails on RTE** (gap 3.0 points).
  The RTE gap is larger than the seed-to-seed spread (about 1.3 points), so it is unlikely to be noise alone;
  an independent rerun of the clean RTE runs (from the backdoor study) gave an even larger gap of 5.1 points.
- **Where LoRA breaks:** on the smallest dataset (RTE, 2,490 training examples) with short training and no
  intermediate-task (MNLI) initialisation, and, under poisoning, when a small dataset is heavily poisoned
  (RTE at 30% flipped labels).
- LoRA was also 1.5 to 1.8× faster per run in our setup, although speed was not part of the claim.
