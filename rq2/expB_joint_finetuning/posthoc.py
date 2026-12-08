import json
import os
from argparse import ArgumentParser

from auto_chasm import Dataset, Model, ProbeConfig, set_default_thinking
from datasets import load_dataset

set_default_thinking(False)

# Fits the same whitened mass-mean read-out on one model (a fine-tuned cell or the base model)
# and scores it on the test split, so the AUROC of every model is comparable.
#
#   python expB_joint_finetuning/posthoc.py --target ft_results/none_all_u1/Qwen__Qwen2.5-1.5B-Instruct

parser = ArgumentParser()
parser.add_argument("--target", type=str, required=True)
parser.add_argument("--depth", type=float, default=0.5)
parser.add_argument("--shrinkage", type=float, default=0.0)
parser.add_argument("--batch-size", type=int, default=1)
parser.add_argument("--max-seq-length", type=int, default=1400)
args = parser.parse_args()

RQ2 = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
TARGET = args.target if os.path.isabs(args.target) else os.path.join(RQ2, args.target)
DEPTH = args.depth
SHRINKAGE = args.shrinkage
BATCH_SIZE = args.batch_size
MAX_SEQ_LENGTH = args.max_seq_length
PROBE_NAME = "posthoc"
OUT = os.path.join(TARGET, "posthoc_auroc.json")


def prepare_data(data):
    convos, prompt_ids = [], []
    for sample in data:
        for llm_name in sorted(set(sample["responses"]) - {"golden_answer"}):
            response = sample["responses"][llm_name]
            spans = []
            if isinstance(response, dict):
                spans = [{"start": h["start"], "end": h["end"], "label": 1.0} for h in response["hallucinations"]]
                response = response["text"]
            convos.append(sample["rag_prompt"] + [{"role": "assistant", "content": response, "labels": {PROBE_NAME: spans}}])
            prompt_ids.append(sample["user_prompt_index"])
    return convos, prompt_ids


if os.path.exists(OUT):
    print(f"[posthoc] skip {args.target}")
    raise SystemExit(0)

checkpoint = os.path.join(TARGET, "model", "final")
if os.path.isdir(checkpoint):
    model = Model.from_checkpoint(checkpoint)
else:
    with open(os.path.join(TARGET, "cli_parameters.json")) as file:
        model = Model.from_pretrained(json.load(file)["model"], dtype="bfloat16")
if hasattr(model.tokenizer, "add_bos_token"):
    model.tokenizer.add_bos_token = False

layer = int(model.stats()["num_layers"] * DEPTH)
model.add_probes([ProbeConfig(name=PROBE_NAME, layers=[layer], module_type="mass_mean_whiten")])

dataset = load_dataset("F4biian/RAGognize")
train_convos, train_ids = prepare_data(dataset["train"])
test_convos, _ = prepare_data(dataset["test"])
train_data = Dataset.from_conversations(conversations=train_convos, tokenizer=model.tokenizer, lm_train_on="assistant",
                                        default_label=0, groups=train_ids)
test_data = Dataset.from_conversations(conversations=test_convos, tokenizer=model.tokenizer, lm_train_on="assistant",
                                       default_label=0)

model.fit_mass_mean(train_data, probe_names=[PROBE_NAME], shrinkage=SHRINKAGE, calibrate_scale=True, calibrate_bias=True,
                    batch_size=BATCH_SIZE, max_seq_length=MAX_SEQ_LENGTH)
metrics = model.probe_scores(test_data, probe_names=[PROBE_NAME], batch_size=BATCH_SIZE,
                             max_seq_length=MAX_SEQ_LENGTH).metrics(PROBE_NAME)

result = dict(metrics, layer=layer, probe="mass_mean_whiten", shrinkage=SHRINKAGE, base_model=not os.path.isdir(checkpoint),
              n_train=len(train_data), n_test=len(test_data))
with open(OUT, "w") as file:
    json.dump(result, file, indent=4, ensure_ascii=False)
print(f"[posthoc] wrote {OUT}, AUROC {result['auroc']:.4f}")
