from auto_chasm import Model, set_default_thinking, ProbeConfig, Dataset
from datasets import load_dataset
import os
import json
from argparse import ArgumentParser
import random
import numpy as np

set_default_thinking(False)

parser = ArgumentParser()

parser.add_argument("--test-subsample-size", type=int, default=1000)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--temperature", type=float, default=1.0)
parser.add_argument("--max-tokens", type=int, default=768)
parser.add_argument("--model", type=str, default="HuggingFaceTB/SmolLM2-135M")
# e.g. [17]
parser.add_argument("--steering-layers", type=str, default="[]")
parser.add_argument("--steering-strength", type=float, default=0.3)
parser.add_argument("--steering-answ-type", type=str, choices=["answerable", "unanswerable", "both"], default="both")
parser.add_argument("--checkpoint", type=str, default=None)
parser.add_argument("--exp-name", type=str, default="generations")
parser.add_argument("--split", type=str, choices=["train", "test"], default="test")
parser.add_argument("--prompts-file", type=str, default=None)

args = parser.parse_args()

SUBSAMPLE_SIZE = args.test_subsample_size
SEED = args.seed
TEMPERATURE = args.temperature
MAX_TOKENS = args.max_tokens
MODEL = args.model
STEERING_LAYERS = json.loads(args.steering_layers)
STEERING_STRENGTH = args.steering_strength
STEERING_ANSW_TYPE = args.steering_answ_type
CHECKPOINT = args.checkpoint
EXP_NAME = args.exp_name
SPLIT = args.split
PROMPTS_FILE = args.prompts_file

random.seed(SEED)

# relative to the calling folder, e.g. rq2/results
RESULTS_FOLDER = os.path.abspath(os.path.join("results", EXP_NAME, MODEL.replace("/", "__")))

os.makedirs(RESULTS_FOLDER, exist_ok=True)

if CHECKPOINT:
    model = Model.from_checkpoint(CHECKPOINT)
else:
    model = Model.from_pretrained(MODEL, dtype="bfloat16")

dataset = load_dataset("F4biian/RAGognize")


def prepare_data(data, probe_name: str, llm_name_filter=None, llm_name_ignore_list=None, prompt_type=None):
    convos = []
    prompt_ids = []

    answerable_only = {
        "answerable": True,
        "unanswerable": False,
    }.get(prompt_type, None)

    for sample in data:
        msgs = sample["rag_prompt"]

        if answerable_only is not None:
            if answerable_only != sample["answerable"]:
                continue

        for llm_name in sample["responses"]:
            if llm_name_ignore_list and llm_name in llm_name_ignore_list:
                continue

            if not llm_name_filter or llm_name in llm_name_filter:
                resp = sample["responses"][llm_name]
                hallucinated_token_weights = []
                if isinstance(resp, dict):
                    resp = resp["text"]

                    hallucinated_token_weights = [
                        {
                            "start": h["start"],
                            "end": h["end"],
                            "label": 1,
                        }
                        for h in sample["responses"][llm_name]["hallucinations"]
                    ]

                if not isinstance(resp, str):
                    raise Exception("A response must be a string!")

                convos.append(
                    msgs + [{
                        "role": "assistant",
                        "content": resp,
                        "labels": {
                            probe_name: hallucinated_token_weights
                        }
                    }]
                )
                prompt_ids.append(sample["user_prompt_index"])

    return convos, prompt_ids

THETA_CACHE = os.path.abspath("theta_cache")
os.makedirs(THETA_CACHE, exist_ok=True)

if len(STEERING_LAYERS) > 0:
    model.add_probes([
        ProbeConfig(name=f"L{i}", layers=[i], module_config={"out_features": 1})
        for i in STEERING_LAYERS
    ])

    key = f"{MODEL.replace('/', '__')}_{STEERING_ANSW_TYPE}"
    paths = {i: os.path.join(THETA_CACHE, f"{key}_L{i}.npy") for i in STEERING_LAYERS}

    if all(os.path.exists(p) for p in paths.values()):
        thetas = {i: np.load(p) for i, p in paths.items()}
        print(f"[gen] loaded cached theta for {STEERING_ANSW_TYPE}")
    else:
        train_convos, train_prompt_ids = prepare_data(
            dataset["train"], "halluc", llm_name_ignore_list=["golden_answer"], prompt_type=STEERING_ANSW_TYPE)
        train_data = Dataset.from_conversations(
            conversations=train_convos,
            tokenizer=model.tokenizer,
            default_label=0,
            groups=train_prompt_ids
        )
        res = model.fit_mass_mean(train_data, whiten=False, shrinkage=0.0, max_seq_length=1800)
        thetas = {i: res[f"L{i}"]["theta"] for i in STEERING_LAYERS}
        for i, p in paths.items():
            np.save(p, thetas[i])

    def push_along_theta(model, theta, k):
        delta = model.to_tensor((k * np.asarray(theta)).astype(np.float32))
        def steer(hidden, head, logits):
            return hidden + delta
        return steer

    for number in STEERING_LAYERS:
        model.enable_steering(f"L{number}", steer_fn=push_along_theta(model, thetas[number], k=STEERING_STRENGTH))

if SPLIT == "test":
    user_prompt_idxs = random.sample(list(set(dataset["test"]["user_prompt_index"])), SUBSAMPLE_SIZE // 2)
else:
    user_prompt_idxs = set(dataset["train"]["user_prompt_index"])

with open(os.path.join(RESULTS_FOLDER, "cli_parameters.json"), "w") as file:
    json.dump(vars(args), file, indent=4, ensure_ascii=False)

all_responses = []
prompts = dataset[SPLIT]
if PROMPTS_FILE:
    # same order and prompt ids as the split
    with open(PROMPTS_FILE, "r") as file:
        prompts = json.load(file)
    if len(prompts) != len(dataset[SPLIT]):
        raise Exception(f"{PROMPTS_FILE} does not have the prompts of the {SPLIT} split")

for i, sample in enumerate(prompts):
    if sample["user_prompt_index"] not in user_prompt_idxs:
        continue

    msgs = sample["rag_prompt"]
    resp: str = model.generate(messages=msgs, max_tokens=MAX_TOKENS, temperature=TEMPERATURE)

    all_responses.append({
        "i": i,
        "user_prompt_index": sample["user_prompt_index"],
        "answerable": sample["answerable"],
        "prompt_messages": msgs,
        "response": resp,
    })

with open(os.path.join(RESULTS_FOLDER, "responses.json"), "w") as file:
    json.dump(all_responses, file, indent=4, ensure_ascii=False)