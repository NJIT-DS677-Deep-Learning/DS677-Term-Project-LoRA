# DS677-Term-Project-LoRA

We claim that LoRA (rank 8, applied to the query and value projections) on RoBERTa-base comes within 1 accuracy point of full fine-tuning on the SST-2, QNLI, RTE validation set while training less than 5% of the parameters and using less peak GPU memory, and we will test it against full fine-tuning and a TF-IDF + logistic regression baseline on SST-2, QNLI, RTE.
We further investigate its security implications by evaluating its robustness against training-time poisoning and backdoor attacks, comparing its performance with full fine-tuning.
