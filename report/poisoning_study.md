# Untargeted poisoning: label flipping (LoRA vs full fine-tuning)

> Draft by Hany. Where this goes in the report (D or E) is a team decision.
> Numbers: `experiments/results/tables/results.md`; figures: `experiments/results/figures/`.

## Setup

Following the untargeted poisoning attack in Liang et al. (2025), an attacker flips the labels of a random
fraction ρ of the **training** examples (ρ = 0.1, 0.2, 0.3). The validation sets stay clean, so the metric is
clean validation accuracy. Everything else is held fixed: same model, hyperparameters and epochs as the
clean runs; the flipped examples are chosen by the seed, so full fine-tuning, LoRA and the TF-IDF baseline
see exactly the same poisoned data for a given seed. Three seeds per setting, 108 runs in total
(3 datasets × 3 methods × 4 rates × 3 seeds). At ρ = 0.3 this flips 20,205 SST-2, 31,423 QNLI and 747 RTE
training labels.

## Results

| Dataset | Method | 0% | 10% | 20% | 30% | Drop at 30% |
|---|---|---|---|---|---|---|
| SST-2 | TF-IDF + LR | 82.80 | 80.43 ± 0.76 | 80.08 ± 0.46 | 76.95 ± 0.23 | 5.85 |
| SST-2 | Full fine-tuning | 94.27 ± 0.20 | 93.88 ± 0.67 | 93.54 ± 0.52 | 92.47 ± 0.54 | 1.80 |
| SST-2 | LoRA (r = 8) | 93.73 ± 0.18 | 93.46 ± 0.53 | 93.08 ± 0.29 | 92.97 ± 1.00 | 0.76 |
| QNLI | TF-IDF + LR | 61.07 | 61.11 ± 0.47 | 60.38 ± 0.18 | 59.40 ± 0.17 | 1.67 |
| QNLI | Full fine-tuning | 92.62 ± 0.19 | 91.88 ± 0.12 | 90.68 ± 0.11 | 88.33 ± 0.21 | 4.29 |
| QNLI | LoRA (r = 8) | 92.09 ± 0.16 | 91.25 ± 0.20 | 90.55 ± 0.36 | 89.11 ± 0.61 | 2.98 |
| RTE | TF-IDF + LR | 49.82 | 50.42 ± 2.12 | 50.06 ± 8.16 | 48.62 ± 1.67 | 1.20 |
| RTE | Full fine-tuning | 77.26 ± 1.25 | 71.60 ± 1.71 | 68.59 ± 3.08 | 62.82 ± 3.15 | 14.44 |
| RTE | LoRA (r = 8) | 74.25 ± 1.27 | 71.48 ± 1.30 | 68.47 ± 1.04 | 56.44 ± 2.92 | 17.81 |

*Clean validation accuracy (%), mean ± std over 3 seeds; "drop" = clean accuracy − accuracy at 30%.*

![Accuracy vs poisoning rate](../experiments/results/figures/poison_accuracy.png)

![Degradation from clean accuracy](../experiments/results/figures/poison_degradation.png)

## Findings

1. **Large datasets are robust to label flipping for both methods.** Even with 30% of training labels wrong,
   SST-2 loses under 2 points and QNLI under 4.5 points. With tens of thousands of examples the correct labels
   still dominate each batch, and pre-training provides a strong prior.
2. **On SST-2 and QNLI, LoRA degrades less than full fine-tuning.** At 30% flipped, LoRA loses 0.76 vs
   1.80 points on SST-2 and 2.98 vs 4.29 on QNLI, and LoRA's absolute accuracy ends up higher than full
   fine-tuning's on both tasks.
3. **On RTE, poisoning is severe and LoRA breaks down at the highest rate.** RTE has only 2,490 training
   examples, so 30% flipped means 747 wrong labels. Up to 20% the two methods are close (LoRA's drop is
   smaller), but at 30% LoRA falls to 56.4% versus 62.8% for full fine-tuning: a drop of 17.8 vs 14.4 points.
4. **The TF-IDF baseline loses the most on SST-2** (5.85 points), more than either fine-tuned model,
   which shows the value of pre-training for robustness and not only for clean accuracy.

## Comparison with Liang et al. (2025)

Liang et al. argue theoretically and show empirically that LoRA is **less** robust than full fine-tuning to
untargeted poisoning, with a small gap on SST-2 and a larger one on tasks such as QNLI. Our results agree only
partly:

- **RTE at 30%** agrees with their finding: LoRA degrades more.
- **SST-2 and QNLI** show the opposite: LoRA degrades less.

Possible reasons, which we cannot separate with our experiments:

- **Different setup.** They use BERT-large, sequences of 512 tokens, batch size 8 and up to 10,000 steps;
  we use RoBERTa-base with 3 epochs on the large tasks.
- **Memorisation needs time and capacity.** Full fine-tuning can fit the flipped labels (as in Zhang et al.,
  "Rethinking generalization"), but this takes many updates. With short training, its larger capacity may
  hurt it more than LoRA's restricted low-rank update; with long training, as in Liang et al., LoRA's
  restriction may become the weaker point. RTE, where we train 10 epochs on a small set, is the setting
  closest to long training per example, and it is where we see their result.
- **Noise on RTE.** Standard deviations of 3 points at 20–30% mean the RTE comparison rests on few examples.

**Takeaway:** in our setting LoRA is not less robust to label flipping on the two large datasets, and becomes
less robust only when a small dataset is heavily poisoned. Testing longer training on SST-2 and QNLI would show
whether the ordering reverses, as Liang et al.'s results suggest.
