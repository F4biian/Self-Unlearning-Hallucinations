# RQ2: Does a stronger signal reduce hallucinations, and what else does?

Three experiments, each with its own README. All commands run from `rq2/`.

- [`expA_steering`](expA_steering): Qwen2.5-1.5B-Instruct steered along the hallucination direction
- [`expB_joint_finetuning`](expB_joint_finetuning): Qwen2.5-1.5B-Instruct fine-tuned with a probe trained jointly,
  and the fine-tuned models steered again
- [`expC_own_responses`](expC_own_responses): Llama-2-7b-chat and Llama-3.1-8B-Instruct fine-tuned on own and
  foreign responses, with a probe or with unlearning, and where unlearning acts in the LoRA update

Answers are judged with `../core/judge.sh`, which needs `OPENROUTER_API_KEY`.
