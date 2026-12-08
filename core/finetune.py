import math

from auto_chasm import LoraConfig, Model, Dataset, ProbeConfig, Trainer, JointLoss, ModuleSpec, set_default_thinking
from datasets import load_dataset
import random
import json
import os
from argparse import ArgumentParser

set_default_thinking(False)

parser = ArgumentParser()

parser.add_argument("--val-fraction", type=float, default=0.10)
parser.add_argument("--batch-size", type=int, default=1)
parser.add_argument("--grad-accum-steps", type=int, default=8)
parser.add_argument("--save-steps-in-epochs", type=float, default=0.5)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--max-seq-length", type=int, default=1400)
parser.add_argument("--num-epochs", type=float, default=5.0)
parser.add_argument("--learning-rate", type=float, default=2e-4)
parser.add_argument("--mix-one", action="store_true")
parser.add_argument("--probe-type", type=str, choices=["none", "linear", "mlp", "mass_mean", "mass_mean_whiten"], default="none")
parser.add_argument("--probe-target", type=str, choices=["halluc", "answerable"], default="halluc")
parser.add_argument("--probe-layer-depth", type=float, default=0.5)
parser.add_argument("--probe-lambda", type=float, default=1.0)
parser.add_argument("--mass-mean-shrinkage", type=float, default=0.0)
parser.add_argument("--freeze-probe-head", action="store_true")
parser.add_argument("--untrain-weight", type=float, default=None)
parser.add_argument("--early-stp-patience", type=int, default=3)
parser.add_argument("--llm-name-filter", type=str, default='["Llama-2-7b-chat-hf"]')
parser.add_argument("--exp-name", type=str, default="ft")
parser.add_argument("--model", type=str, default="Llama-2-7b-chat-hf")
parser.add_argument("--lora-rank", type=int, default=32)
parser.add_argument("--lora-alpha", type=int, default=16)
parser.add_argument("--lora-dropout", type=float, default=0.0)
parser.add_argument("--weight-decay", type=float, default=0.0)
parser.add_argument("--warmup-ratio", type=float, default=0.1)
parser.add_argument("--lm-weight-normalization", type=str, choices=["tokens", "weights"], default="tokens")
parser.add_argument("--data-file", type=str, default=None)
parser.add_argument("--init-checkpoint", type=str, default=None)
parser.add_argument("--special-kl", action="store_true")

args = parser.parse_args()

VAL_FRACTION = args.val_fraction
BATCH_SIZE = args.batch_size
GRAD_ACCUM_STEPS = args.grad_accum_steps
SAVE_STEPS_IN_EPOCHS = args.save_steps_in_epochs
SEED = args.seed
MAX_SEQ_LENGTH = args.max_seq_length
NUM_EPOCHS = args.num_epochs
LEARNING_RATE = args.learning_rate
MIX_ONE = args.mix_one
PROBE_TYPE = args.probe_type
PROBE_TARGET = args.probe_target
PROBE_LAYER_DEPTH = args.probe_layer_depth
LAMBDA = args.probe_lambda
MASS_MEAN_SHRINKAGE = args.mass_mean_shrinkage
FREEZE_PROBE_HEAD = args.freeze_probe_head
UNTRAIN_WEIGHT = args.untrain_weight
EARLY_STP_PATIENCE = args.early_stp_patience
LLM_NAME_FILTER = json.loads(args.llm_name_filter)
EXP_NAME = args.exp_name
MODEL = args.model
LORA_RANK = args.lora_rank
LORA_ALPHA = args.lora_alpha
LORA_DROPOUT = args.lora_dropout
WEIGHT_DECAY = args.weight_decay
WARMUP_RATIO = args.warmup_ratio
DATA_FILE = args.data_file
LM_WEIGHT_NORMALIZATION = args.lm_weight_normalization

if DATA_FILE and args.probe_type != "none":
    raise Exception("--data-file has no probe labels, use --probe-type none")

IS_MASS_MEAN = PROBE_TYPE in ["mass_mean", "mass_mean_whiten"]
# halluc: one label per response token, answ: one label per conversation
PROBE_NAME = "halluc" if PROBE_TARGET == "halluc" else "answ"

# relative to the calling folder, e.g. rq2/ft_results
RESULTS_FOLDER = os.path.abspath(os.path.join("ft_results", EXP_NAME, MODEL.replace("/", "__")))

os.makedirs(RESULTS_FOLDER, exist_ok=True)

random.seed(SEED)

if args.init_checkpoint:
    model = Model.from_checkpoint(args.init_checkpoint)
    if model._base_model_name != MODEL:
        raise Exception(f"{args.init_checkpoint} is a fine-tune of {model._base_model_name}, not of {MODEL}")
else:
    model = Model.from_pretrained(
        MODEL,
        lora=LoraConfig(rank=LORA_RANK, alpha=LORA_ALPHA, dropout=LORA_DROPOUT, target_modules=None),
        dtype="bfloat16"
    )

if hasattr(model.tokenizer, "add_bos_token"):
    model.tokenizer.add_bos_token = False

model_stats = model.stats()
del model_stats["lora_targetable_modules"]

print("model_stats:", model_stats)

def prepare_untrain_data(data, add_probe: bool=False, llm_name_filter=None, llm_name_ignore_list=None, mix_one: bool=False, untrain_weight: float=None):
    convos = []
    prompt_ids = []

    for i, sample in enumerate(data):
        msgs = sample["rag_prompt"]

        all_llm_names = set(llm_name_filter or list(sample["responses"].keys()))

        allowed_llm_names = all_llm_names.difference(llm_name_ignore_list or [])
        allowed_llm_names = list(sorted(allowed_llm_names))
        if mix_one:
            allowed_llm_names = [allowed_llm_names[i % len(allowed_llm_names)]]

        for llm_name in allowed_llm_names:
            if not llm_name_filter or llm_name in llm_name_filter:
                resp = sample["responses"][llm_name]
                hallucinated_token_weights_lm_head = []
                hallucinated_tokens_probe = []
                if isinstance(resp, dict):
                    resp = resp["text"]

                    hallucinated_token_weights_lm_head = [
                        {
                            "start": h["start"],
                            "end": h["end"],
                            "weight": untrain_weight,
                        }
                        for h in sample["responses"][llm_name]["hallucinations"]
                    ]

                    hallucinated_tokens_probe = [
                        {
                            "start": h["start"],
                            "end": h["end"],
                            "label": 1.0,
                        }
                        for h in sample["responses"][llm_name]["hallucinations"]
                    ]

                if not isinstance(resp, str):
                    raise Exception("A response must be a string!")

                labels = {}
                prompt_msgs = msgs

                if add_probe and PROBE_TARGET == "halluc":
                    labels["halluc"] = hallucinated_tokens_probe
                elif add_probe:
                    # read on the last token before the answer; 1 = the passages cannot answer the prompt
                    prompt_msgs = msgs[:-1] + [{
                        **msgs[-1],
                        "labels": {"answ": [{"at": "after", "index": -1,
                                             "label": float(not sample["answerable"])}]},
                    }]
                if untrain_weight is not None:
                    labels["lm_head"] = hallucinated_token_weights_lm_head

                convos.append(
                    prompt_msgs + [{
                        "role": "assistant",
                        "content": resp,
                        "labels": labels
                    }]
                )
                prompt_ids.append(sample["user_prompt_index"])

    return convos, prompt_ids

def prepare_custom_data(path, untrain_weight: float=None):
    # [{"user_prompt_index", "prompt_messages", "response", "spans": [{"start", "end", "weight"}]}, ...]
    with open(path, "r") as file:
        samples = json.load(file)

    convos = []
    prompt_ids = []
    for sample in samples:
        labels = {}
        spans = [
            {
                "start": span["start"],
                "end": span["end"],
                "weight": span.get("weight", untrain_weight),
            }
            for span in sample["spans"]
        ]
        if any(span["weight"] is not None for span in spans):
            labels["lm_head"] = spans
        convos.append(
            sample["prompt_messages"] + [{
                "role": "assistant",
                "content": sample["response"],
                "labels": labels
            }]
        )
        prompt_ids.append(sample["user_prompt_index"])

    return convos, prompt_ids

def drop_empty_lm_loss(data):
    # a response that is hallucinated from start to end has no LM loss left
    if not DATA_FILE and UNTRAIN_WEIGHT is None:
        return data
    if not any("lm_head" in s["labels"] for s in data.samples):
        return data
    kept = [s for s in data.samples if any(s["labels"]["lm_head"][:MAX_SEQ_LENGTH])]
    print(f"dropped {len(data) - len(kept)} samples with an all-zero LM loss")
    return Dataset(kept, tokenizer=model.tokenizer)

dataset = load_dataset("F4biian/RAGognize")

if DATA_FILE:
    train_convos, train_prompt_ids = prepare_custom_data(DATA_FILE, untrain_weight=UNTRAIN_WEIGHT)
else:
    train_convos, train_prompt_ids = prepare_untrain_data(dataset["train"], add_probe=(PROBE_TYPE != "none"), llm_name_filter=LLM_NAME_FILTER, llm_name_ignore_list=["golden_answer"], mix_one=MIX_ONE, untrain_weight=UNTRAIN_WEIGHT)
train_data = Dataset.from_conversations(
    conversations=train_convos,
    tokenizer=model.tokenizer,
    lm_train_on="assistant",
    default_label=0,
    groups=train_prompt_ids,
)
train_data = drop_empty_lm_loss(train_data)
train_data, val_data = train_data.split(
    val_fraction=VAL_FRACTION,
    seed=SEED,
    groups="group",
)

iters_per_epoch = math.ceil(len(train_data) / BATCH_SIZE)
save_and_eval_steps = int(iters_per_epoch * SAVE_STEPS_IN_EPOCHS)
num_iters = int(iters_per_epoch * NUM_EPOCHS)

test_convos, _ = prepare_untrain_data(dataset["test"], add_probe=(PROBE_TYPE != "none"), llm_name_filter=LLM_NAME_FILTER, llm_name_ignore_list=["golden_answer"], untrain_weight=UNTRAIN_WEIGHT)
test_data = Dataset.from_conversations(
    conversations=test_convos,
    tokenizer=model.tokenizer,
    lm_train_on="assistant",
    default_label=0,
)
test_data = drop_empty_lm_loss(test_data)

spec = None
if PROBE_TYPE == "linear":
    spec = ModuleSpec.linear(out_features=1, input_layer_norm=False, bias=True)
elif PROBE_TYPE == "mlp":
    spec = ModuleSpec.mlp(hidden_dims=(1024, 1024), out_features=1, activation="relu", dropout=0.0, input_layer_norm=False, bias=True)
elif IS_MASS_MEAN:
    spec = PROBE_TYPE

if spec is not None:
    model.add_probes([
        ProbeConfig(
            name=PROBE_NAME,
            layers=[min(int(model.stats()["num_layers"] * PROBE_LAYER_DEPTH), model.stats()["num_layers"] - 1)],
            module_type=spec,
        )
    ])

with open(os.path.join(RESULTS_FOLDER, "model_stats.json"), "w") as file:
    json.dump(model_stats, file, indent=4, ensure_ascii=False)

with open(os.path.join(RESULTS_FOLDER, "cli_parameters.json"), "w") as file:
    json.dump(vars(args), file, indent=4, ensure_ascii=False)

if IS_MASS_MEAN:
    model.fit_mass_mean(
        train_data,
        probe_names=[PROBE_NAME],
        shrinkage=MASS_MEAN_SHRINKAGE,
        calibrate_scale=True,
        calibrate_bias=True,
        batch_size=BATCH_SIZE,
        max_seq_length=MAX_SEQ_LENGTH,
    )

print("len(train_data):", len(train_data))
print("len(val_data):  ", len(val_data))
print("len(test_data): ", len(test_data))
print("iters_per_epoch (train):", iters_per_epoch)
print("num_iters (train):      ", num_iters)
print("save_and_eval_steps:    ", save_and_eval_steps)

model.prepare_for_joint_training()
model.enable_gradient_checkpointing()

if spec is not None and FREEZE_PROBE_HEAD:
    # with one label per prompt the train set is separable and a trainable head would grow without bound
    model.freeze_probe(PROBE_NAME)

if spec is not None:
    loss_args = dict(weights={"lm_head": 1.0, PROBE_NAME: LAMBDA}, class_weights="balanced", lm_weight_normalization=LM_WEIGHT_NORMALIZATION)
else:
    loss_args = dict(lm_weight_normalization=LM_WEIGHT_NORMALIZATION)
if args.special_kl:
    from special_kl import SpecialKLLoss
    loss = SpecialKLLoss(model.model, model.tokenizer, **loss_args)
else:
    loss = JointLoss(**loss_args)

trainer = Trainer(
    model=model,
    learning_rate=LEARNING_RATE,
    loss_fn=loss,
    weight_decay=WEIGHT_DECAY,
    grad_accum_steps=GRAD_ACCUM_STEPS,
    batch_size=BATCH_SIZE,
    save_steps=0,
    eval_steps=save_and_eval_steps,
    logging_steps=save_and_eval_steps,
    num_iters=num_iters,
    max_seq_length=MAX_SEQ_LENGTH,
    early_stopping_patience=EARLY_STP_PATIENCE,
    restore_best_weights=True,
    history_save_frequency="val",
    lr_schedule="cosine",
    warmup_ratio=WARMUP_RATIO,
    output_dir=os.path.join(RESULTS_FOLDER, "model"),
    seed=SEED,
    verbose=True,
)

trainer.train(
    train_data=train_data,
    val_data=val_data,
)

if spec is not None:
    test_probe_metrics = model.probe_scores(
        test_data,
        probe_names=[PROBE_NAME],
        batch_size=BATCH_SIZE,
        max_seq_length=MAX_SEQ_LENGTH,
    ).metrics(PROBE_NAME)
    print("test probe metrics (best val checkpoint):", test_probe_metrics)
    with open(os.path.join(RESULTS_FOLDER, "test_probe_metrics.json"), "w") as file:
        json.dump(test_probe_metrics, file, indent=4, ensure_ascii=False)
