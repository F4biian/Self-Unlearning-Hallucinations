# RQ3: Self-training on own, self-labeled answers

Qwen3.5-4B answers the RAGognize train prompts, asks itself for every sentence whether the passages support it,
and is fine-tuned on its own answers: normal loss where it says yes, unlearning where it says no. No gold labels,
no teacher. All commands run from `rq3/`.

- [`expA_self_unlearning`](expA_self_unlearning): one round (RQ3.1)
- [`expB_benchmarks`](expB_benchmarks): five capability benchmarks (RQ3.2)
- [`expC_self_loop`](expC_self_loop): a second round (RQ3.2)

Shared by the experiments: `data_creation.py` builds the training data, `selflabel.py` turns the model's answers
into sentence weights, `random_data.py` shuffles them for the control, and `judge.py` rates the test answers.
Fine-tuning and generation come from `core`.
