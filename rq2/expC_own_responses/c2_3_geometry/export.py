from auto_chasm import Model, Dataset, set_default_thinking
from auto_chasm.trainers._loss_ce import weighted_lm_ce
from datasets import load_dataset
from argparse import ArgumentParser
import json
import os
import random
import torch

set_default_thinking(False)

# Runs in the auto-chasm environment. Writes everything the MAttr fit needs into --out:
#   adapter/      the cell's LoRA as a plain PEFT adapter
#   data.jsonl    the cell's own training data: token ids + the LM-loss weight of every token
#   val.jsonl     the same for the cell's whole validation split (never trained on), shuffled
#   check.json    reference losses of a few samples, with and without the LoRA

parser = ArgumentParser()
# e.g. ft_results/llama2_none_own_um16/meta-llama__Llama-2-7b-chat-hf
parser.add_argument("--cell", type=str, required=True)
parser.add_argument("--out", type=str, required=True)
parser.add_argument("--n-samples", type=int, default=2000)
# None: the whole validation split
parser.add_argument("--n-val", type=int, default=None)
parser.add_argument("--n-check", type=int, default=3)
parser.add_argument("--dtype", type=str, default="bfloat16")

args = parser.parse_args()

CELL = args.cell
OUT = args.out
N_SAMPLES = args.n_samples
N_VAL = args.n_val
N_CHECK = args.n_check
DTYPE = args.dtype

os.makedirs(OUT, exist_ok=True)

# Everything about the data comes from the cell itself, so it is exactly what the LoRA was trained on
with open(os.path.join(CELL, "cli_parameters.json")) as file:
    cli = json.load(file)

MODEL = cli["model"]
UNTRAIN_WEIGHT = cli["untrain_weight"]
LLM_NAME_FILTER = json.loads(cli["llm_name_filter"] or "null")
MAX_SEQ_LENGTH = cli["max_seq_length"]
SEED = cli["seed"]

if cli.get("mix_one"):
    raise Exception("--mix-one cells are not supported here")
if cli.get("probe_type", "none") != "none":
    raise Exception("only cells without a probe (the masking sweep) are supported here")

model = Model.from_checkpoint(os.path.join(CELL, "model", "final"), dtype=DTYPE)

if hasattr(model.tokenizer, "add_bos_token"):
    model.tokenizer.add_bos_token = False

peft_model = model.raw_model
peft_model.save_pretrained(os.path.join(OUT, "adapter"))
print("saved PEFT adapter to", os.path.join(OUT, "adapter"))


# Same as prepare_untrain_data in finetune.py, without the probe part
def prepare_data(data):
    convos = []
    prompt_ids = []

    for sample in data:
        all_llm_names = set(LLM_NAME_FILTER or list(sample["responses"].keys()))
        allowed_llm_names = list(sorted(all_llm_names.difference(["golden_answer"])))

        for llm_name in allowed_llm_names:
            resp = sample["responses"][llm_name]
            lm_weights = []
            if isinstance(resp, dict):
                lm_weights = [
                    {"start": h["start"], "end": h["end"], "weight": UNTRAIN_WEIGHT}
                    for h in resp["hallucinations"]
                ]
                resp = resp["text"]

            labels = {}
            if UNTRAIN_WEIGHT is not None:
                labels["lm_head"] = lm_weights

            convos.append(sample["rag_prompt"] + [{"role": "assistant", "content": resp, "labels": labels}])
            prompt_ids.append(sample["user_prompt_index"])

    return convos, prompt_ids


dataset = load_dataset("F4biian/RAGognize")

train_convos, train_prompt_ids = prepare_data(dataset["train"])
train_data = Dataset.from_conversations(
    conversations=train_convos,
    tokenizer=model.tokenizer,
    lm_train_on="assistant",
    default_label=0,
    groups=train_prompt_ids,
)

# Same as drop_empty_lm_loss in finetune.py
if UNTRAIN_WEIGHT is not None:
    kept = [s for s in train_data.samples if any(s["labels"]["lm_head"][:MAX_SEQ_LENGTH])]
    train_data = Dataset(kept, tokenizer=model.tokenizer)

# The same split as the training run: val.jsonl is data the LoRA never trained on
train_data, val_data = train_data.split(val_fraction=cli["val_fraction"], seed=SEED, groups="group")


def to_samples(data, n):
    samples = []
    for s in data.samples:
        tokens = list(s["tokens"][:MAX_SEQ_LENGTH])
        weights = [float(w) for w in s["labels"]["lm_head"][:MAX_SEQ_LENGTH]]
        if any(w != 0 for w in weights[1:]):
            samples.append({"input_ids": tokens, "weights": weights})
    random.Random(SEED).shuffle(samples)
    return samples[:n]


def write_jsonl(samples, name):
    with open(os.path.join(OUT, name), "w") as file:
        for s in samples:
            file.write(json.dumps(s) + "\n")
    print(f"wrote {len(samples)} samples to", os.path.join(OUT, name))


samples = to_samples(train_data, N_SAMPLES)
write_jsonl(samples, "data.jsonl")
write_jsonl(to_samples(val_data, N_VAL), "val.jsonl")


# Reference losses, computed with auto-chasm's own loss function. The fit checks against these
# that its composed model (all units kept = finetuned, none kept = base) is really this model.
def loss_of(s):
    ids = torch.tensor([s["input_ids"]], device=peft_model.device)
    weights = torch.tensor([s["weights"]], device=peft_model.device)
    with torch.no_grad():
        logits = peft_model(input_ids=ids).logits
    mask = torch.ones_like(weights[:, 1:], dtype=torch.bool)
    return float(weighted_lm_ce(logits[:, :-1].float(), ids[:, 1:], mask, weights[:, 1:]))


check = []
for i, s in enumerate(samples[:N_CHECK]):
    finetuned = loss_of(s)
    with peft_model.disable_adapter():
        base = loss_of(s)
    check.append({"index": i, "finetuned": finetuned, "base": base})
    print(f"check sample {i}: loss finetuned {finetuned:.4f}, base {base:.4f}")

with open(os.path.join(OUT, "check.json"), "w") as file:
    json.dump({"model": MODEL, "dtype": DTYPE, "samples": check}, file, indent=4)
