from auto_chasm import Model, Dataset, JointLoss, Task, LayerSweep, ModuleSpec, ProbeConfig
from datasets import load_dataset
import os
import json
from argparse import ArgumentParser

parser = ArgumentParser()

parser.add_argument("--val-fraction", type=float, default=0.10)
parser.add_argument("--batch-size", type=int, default=1)
parser.add_argument("--grad-accum-steps", type=int, default=4)
parser.add_argument("--save-steps-in-epochs", type=float, default=1.0)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--max-seq-length", type=int, default=1800)
parser.add_argument("--num-epochs", type=float, default=5.0)
parser.add_argument("--learning-rate", type=float, default=2e-4)
parser.add_argument("--lr-schedule", type=str, default="cosine")
parser.add_argument("--warmup-ratio", type=float, default=0.10)
parser.add_argument("--weight-decay", type=float, default=0.0)
parser.add_argument("--early-stopping", type=int, default=3)
parser.add_argument("--early-stopping-min-delta", type=float, default=1e-4)
parser.add_argument("--probe-name", type=str, default="halluc")
parser.add_argument("--probe-type", type=str, choices=["linear", "mlp", "mass_mean", "mass_mean_whiten"], default="linear")
parser.add_argument("--prompt-type", type=str, choices=["answerable", "unanswerable", "both"], default="both")
parser.add_argument("--model", type=str, default="Qwen/Qwen3-0.6B")
parser.add_argument("--exp-name", type=str, default="separability")

args = parser.parse_args()

VAL_FRACTION = args.val_fraction
BATCH_SIZE = args.batch_size
GRAD_ACCUM_STEPS = args.grad_accum_steps
SAVE_STEPS_IN_EPOCHS = args.save_steps_in_epochs
SEED = args.seed
MAX_SEQ_LENGTH = args.max_seq_length
NUM_EPOCHS = args.num_epochs
LEARNING_RATE = args.learning_rate
LR_SCHEDULE = args.lr_schedule
WARMUP_RATIO = args.warmup_ratio
WEIGHT_DECAY = args.weight_decay
EARLY_STOPPING = args.early_stopping
EARLY_STOPPING_MIN_DELTA = args.early_stopping_min_delta
PROBE_NAME = args.probe_name
PROBE_TYPE = args.probe_type
PROMPT_TYPE = args.prompt_type
MODEL = args.model
EXP_NAME = args.exp_name

CURR_DIR = os.path.dirname(os.path.realpath(__file__))
RESULTS_FOLDER = os.path.join(CURR_DIR, "results", EXP_NAME, MODEL.replace("/", "__"))

os.makedirs(RESULTS_FOLDER, exist_ok=True)

model = Model.from_pretrained(MODEL, dtype="bfloat16")

def prepare_data(data, probe_name: str, llm_name_filter=None, llm_name_ignore_list=None):
    convos = []
    prompt_ids = []

    answerable_only = {
        "answerable": True,
        "unanswerable": False,
    }.get(PROMPT_TYPE, None)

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

dataset = load_dataset("F4biian/RAGognize")

train_convos, train_prompt_ids = prepare_data(dataset["train"], probe_name=PROBE_NAME, llm_name_ignore_list=["golden_answer"])
train_data = Dataset.from_conversations(
    conversations=train_convos,
    tokenizer=model.tokenizer,
    default_label=0,
    groups=train_prompt_ids,
)
train_data, val_data = train_data.split(
    val_fraction=VAL_FRACTION,
    seed=SEED,
    groups="group",
)

# ceil
iters_per_epoch = -(-len(train_data) // BATCH_SIZE)
save_and_eval_steps = int(iters_per_epoch * SAVE_STEPS_IN_EPOCHS)
num_iters = int(iters_per_epoch * NUM_EPOCHS)

test_convos, test_prompt_ids = prepare_data(dataset["test"], probe_name=PROBE_NAME, llm_name_ignore_list=["golden_answer"])
test_data = Dataset.from_conversations(
    conversations=test_convos,
    tokenizer=model.tokenizer,
    default_label=0,
    groups=test_prompt_ids,
)

print("len(train_data):", len(train_data))
print("len(val_data):  ", len(val_data))
print("len(test_data): ", len(test_data))
print("iters_per_epoch (train):", iters_per_epoch)
print("num_iters (train):      ", num_iters)
print("save_and_eval_steps:    ", save_and_eval_steps)

# Print and store model stats
model_stats = model.stats()
del model_stats["lora_targetable_modules"]
print("model_stats:", model_stats)
with open(os.path.join(RESULTS_FOLDER, "model_stats.json"), "w") as file:
    json.dump(model_stats, file, indent=4, ensure_ascii=False)

with open(os.path.join(RESULTS_FOLDER, "cli_parameters.json"), "w") as file:
    json.dump(vars(args), file, indent=4, ensure_ascii=False)

spec = None
if PROBE_TYPE in ["mass_mean", "mass_mean_whiten"]:
    model.add_probes([
        ProbeConfig(name=f"L{i}", layers=[i], module_config={"out_features": 1})
        for i in range(model.num_layers)
    ])
    if PROBE_TYPE=="mass_mean_whiten":
        model.fit_mass_mean(train_data, batch_size=BATCH_SIZE, max_seq_length=MAX_SEQ_LENGTH, whiten=True, shrinkage=0)
    else:
        model.fit_mass_mean(train_data, batch_size=BATCH_SIZE, max_seq_length=MAX_SEQ_LENGTH, whiten=False)
elif PROBE_TYPE == "linear":
    spec = ModuleSpec.linear(out_features=1, input_layer_norm=False)
elif PROBE_TYPE == "mlp":
    spec = ModuleSpec.mlp(hidden_dims=(256,), out_features=1, activation="relu", dropout=0.0, input_layer_norm=False)
else:
    raise Exception(f"Invalid PROBE_TYPE of '{PROBE_TYPE}'")

if spec is not None:
    # one randomly-initialized linear probe per layer
    sweep = LayerSweep(
        model=model,
        task=Task.binary(),
        module_spec=spec,
        score_metric="val_auroc",
        higher_is_better=True,
        early_stopping_patience=EARLY_STOPPING,
        min_delta=EARLY_STOPPING_MIN_DELTA,
    )

    result = sweep.run(
        train_data=train_data,
        val_data=val_data,
        loss_fn=JointLoss(weights={"lm_head": 0.0}, class_weights="balanced"),
        num_iters=num_iters,
        eval_every=save_and_eval_steps,

        # Trainer kwargs:
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        grad_accum_steps=GRAD_ACCUM_STEPS,
        batch_size=BATCH_SIZE,
        logging_steps=save_and_eval_steps,
        max_seq_length=MAX_SEQ_LENGTH,
        lr_schedule=LR_SCHEDULE,
        warmup_ratio=WARMUP_RATIO,
        output_dir=os.path.join(RESULTS_FOLDER, "training"),
        seed=SEED,
        verbose=True,
    )
    result.to_csv(os.path.join(RESULTS_FOLDER, f"training.csv"))

report = model.evaluate_probes(
    {"val": val_data, "test": test_data},
    n_boot=0,
    seed=SEED,
    batch_size=BATCH_SIZE,
    max_seq_length=MAX_SEQ_LENGTH,
)
report.to_csv(os.path.join(RESULTS_FOLDER, "probes.csv"))