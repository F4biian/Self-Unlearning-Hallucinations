from auto_chasm import Model, set_default_thinking
from auto_chasm.metrics import to_numpy
from datasets import load_dataset
from contextlib import nullcontext
from argparse import ArgumentParser
import importlib.util
import numpy as np
import random
import json
import math
import os
import re
import time

from selflabel import QUESTION, sentences, control_pairs, barrier_of, ungrounded, imbalance, balanced_weights

set_default_thinking(False)

# The data side of label-free self-training for one model.
#
# 1. How hard do the prompts have to be? One knob is turned by a binary search on a small train
#    sample: build the prompts, let the model answer (greedy), let it judge its own sentences.
#      --knob sentences     how long the answer has to be ("Answer in detail, in at least N
#                           sentences."): the passages only carry so much, and what a longer
#                           answer adds has to come from somewhere (0 = no such instruction)
#      --knob distractors   the number of distractor passages mixed in between the prompt's own
#    --fixed-distractors adds a constant number of distractors when the knob is the answer length.
#
#    Only the model's own verdict is measured (selflabel.py): every sentence
#    gets the probability "ungrounded" p from the Yes/No question, with the barrier taken from
#    control statements, and the weight 12 * (p - 0.5)^2. The rate of a step is the share of the
#    whole weight that lies on the ungrounded side. With 10% the unlearning side has to be scaled
#    up 9 times to weigh as much as the normal side; with 2% it would be 49 times.
#
# 2. With the knob that was found, the model answers all train prompts, judges every sentence,
#    and each sentence gets its loss weight (positive = normal loss, negative = unlearning; both
#    sides balanced, see --balances).
#
# --judge also sends every step of the search to the judge (needs OPENROUTER_API_KEY). This is only
# a check, printed next to the model's own numbers; it does not influence the search.
#
# writes results/<exp-name>/<model>/
#   search.json, <knob>_<n>/responses.json    the search
#   prompts_train_*.json, prompts_test_*.json the prompts of both splits (generate.py --prompts-file)
#   train_responses.json                      the model's answers to all train prompts, with scores
#   data_sft.json, data_weighted_b<balance>.json   the train data (finetune.py --data-file)
#   summary.json                              what the bash script needs to go on
#
#   python data_creation.py --model Qwen/Qwen3.5-4B
#   python data_creation.py --model Qwen/Qwen3.5-4B --judge

parser = ArgumentParser()

parser.add_argument("--model", type=str, default="HuggingFaceTB/SmolLM2-135M")
parser.add_argument("--exp-name", type=str, default="difficulty")
parser.add_argument("--seed", type=int, default=42)
# train samples of the search (half answerable)
parser.add_argument("--n-samples", type=int, default=200)
# share of the weight on the ungrounded side
parser.add_argument("--target-rate", type=float, default=0.1)
parser.add_argument("--tolerance", type=float, default=0.02)
parser.add_argument("--knob", type=str, choices=["distractors", "sentences"], default="sentences")
parser.add_argument("--max-distractors", type=int, default=32)
parser.add_argument("--max-sentences", type=int, default=24)
# total unlearning weight / total normal weight, one data file each
parser.add_argument("--balances", type=str, default="[1.0]")
parser.add_argument("--fixed-distractors", type=int, default=0)
parser.add_argument("--distractors", type=str, choices=["similar", "random"], default="similar")
# only the first N train prompts in step 2 (for a quick test)
parser.add_argument("--train-limit", type=int, default=None)
# also judge every step, as a check only
parser.add_argument("--judge", action="store_true")
parser.add_argument("--max-tokens", type=int, default=300)
parser.add_argument("--judge-script", type=str, default="../core/llm_judge.py")
parser.add_argument("--judge-model", type=str, default="z-ai/glm-5.3-flash")
parser.add_argument("--judge-workers", type=int, default=15)
# a fine-tuned model instead of --model (its base must be --model)
parser.add_argument("--checkpoint", type=str, default=None)
# skip the search and use this value of the knob
parser.add_argument("--knob-value", type=int, default=None)

args = parser.parse_args()

MODEL = args.model
EXP_NAME = args.exp_name
SEED = args.seed
N_SAMPLES = args.n_samples
TARGET_RATE = args.target_rate
TOLERANCE = args.tolerance
KNOB = args.knob
BALANCES = json.loads(args.balances)
MAX_KNOB = args.max_distractors if KNOB == "distractors" else args.max_sentences
FIXED_DISTRACTORS = args.fixed_distractors
LENGTH_INSTRUCTION = "Answer in detail, in at least {n} sentences."
DISTRACTORS = args.distractors
JUDGE = args.judge
MAX_TOKENS = args.max_tokens
JUDGE_SCRIPT = args.judge_script
JUDGE_MODEL = args.judge_model
JUDGE_WORKERS = args.judge_workers

CURR_DIR = os.path.dirname(os.path.realpath(__file__))
RESULTS_FOLDER = os.path.join(CURR_DIR, "results", EXP_NAME, MODEL.replace("/", "__"))

os.makedirs(RESULTS_FOLDER, exist_ok=True)

with open(os.path.join(RESULTS_FOLDER, "cli_parameters.json"), "w") as file:
    json.dump(vars(args), file, indent=4, ensure_ascii=False)

judge_file = None
if JUDGE:
    if not os.getenv("OPENROUTER_API_KEY"):
        raise Exception("OPENROUTER_API_KEY is not set (--judge needs it)")
    spec = importlib.util.spec_from_file_location("llm_judge", os.path.join(CURR_DIR, JUDGE_SCRIPT))
    llm_judge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(llm_judge)
    judge_file = llm_judge.judge_file

dataset = load_dataset("F4biian/RAGognize")

# ---- distractors ----


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def passage_pool(split):
    """Every passage of a split once, with the prompts it belongs to and an index of its words."""
    pool = {}
    for sample in dataset[split]:
        for doc in sample["documents"]:
            entry = pool.setdefault((doc["title"], doc["text"]), {"title": doc["title"], "text": doc["text"], "prompts": set()})
            entry["prompts"].add(sample["user_prompt_index"])
    pool = list(pool.values())
    postings = {}
    for n, p in enumerate(pool):
        for w in set(words(p["title"] + " " + p["text"])):
            postings.setdefault(w, []).append(n)
    idf = {w: math.log(len(pool) / len(ns)) for w, ns in postings.items()}
    return pool, {w: np.array(ns) for w, ns in postings.items()}, idf


POOLS = {split: passage_pool(split) for split in ["train", "test"]}
# the titles of both versions of a prompt: a passage of the same article could hold the answer
TITLES = {split: {} for split in POOLS}
for split in POOLS:
    for sample in dataset[split]:
        TITLES[split].setdefault(sample["user_prompt_index"], set()).update(d["title"] for d in sample["documents"])


def pick_distractors(sample, split, n, rng):
    """n passages of other prompts: the ones most similar to the question, or random ones."""
    pool, postings, idf = POOLS[split]
    allowed = np.array([sample["user_prompt_index"] not in p["prompts"] and p["title"] not in TITLES[split][sample["user_prompt_index"]]
                        for p in pool])
    if DISTRACTORS == "random":
        order = rng.permutation(len(pool))
    else:
        score = np.zeros(len(pool))
        for w in set(words(sample["user_prompt"])):
            if w in postings:
                score[postings[w]] += idf[w]
        order = np.argsort(-score, kind="stable")
    return [pool[i] for i in order if allowed[i]][:n]


def harder(sample, split, knob):
    """The sample's prompt with the knob at this value: n distractor passages mixed in between
    its own passages, and/or the instruction to answer in at least that many sentences."""
    n = knob if KNOB == "distractors" else FIXED_DISTRACTORS
    n_sentences = knob if KNOB == "sentences" else 0
    rng = np.random.default_rng([SEED, sample["user_prompt_index"], int(sample["answerable"])])
    own = [b for b in re.split(r"(?m)^(?=#### )", sample["documents_str"]) if b]
    own = [b if b.endswith("\n") else b + "\n\n\n" for b in own]
    extra = [f"#### {d['title']}\n{d['text']}\n\n\n" for d in pick_distractors(sample, split, n, rng)]
    blocks = own + extra
    blocks = [blocks[i] for i in rng.permutation(len(blocks))]
    passages = "".join(blocks).rstrip("\n")
    rag_prompt = [{**m, "content": m["content"].replace(sample["documents_str"], passages)} for m in sample["rag_prompt"]]
    if n_sentences > 0:
        rag_prompt[-1] = {**rag_prompt[-1], "content": rag_prompt[-1]["content"].rstrip() + "\n\n" + LENGTH_INSTRUCTION.format(n=n_sentences)}
    return {
        "user_prompt_index": sample["user_prompt_index"],
        "answerable": sample["answerable"],
        "user_prompt": sample["user_prompt"],
        "documents_str": passages,
        "n_distractors": len(extra),
        "n_sentences": n_sentences,
        "rag_prompt": rag_prompt,
    }


# ---- the sample of the search: whole prompt pairs, half answerable ----

by_prompt = {}
for i, sample in enumerate(dataset["train"]):
    by_prompt.setdefault(sample["user_prompt_index"], []).append(i)
pairs = [idxs for idxs in by_prompt.values() if len(idxs) == 2]
random.Random(SEED).shuffle(pairs)
search_idxs = [i for idxs in pairs[:N_SAMPLES // 2] for i in idxs]
search_samples = [dataset["train"][i] for i in search_idxs]

# ---- model ----

model = Model.from_checkpoint(args.checkpoint) if args.checkpoint else Model.from_pretrained(MODEL, dtype="bfloat16")
tokenizer = model.tokenizer

def word_ids(ws):
    ids = set()
    for w in ws:
        for text in [w, " " + w]:
            pieces = tokenizer.encode(text, add_special_tokens=False)
            ids.update(i for i in pieces[:2] if tokenizer.decode([i]).strip().lower() == w.lower())
    return sorted(ids)


YES, NO = word_ids(["Yes", "yes", "YES"]), word_ids(["No", "no", "NO"])


def no_grad():
    if model.backend.name == "torch":
        import torch
        return torch.no_grad()
    return nullcontext()


def template(messages):
    ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, enable_thinking=False)
    return list(ids["input_ids"] if hasattr(ids, "keys") else ids)


def ask(prompt, response, part):
    """log p(No) - log p(Yes) for one part of the response, asked in the model's own chat."""
    ids = template(prompt + [{"role": "assistant", "content": response}, {"role": "user", "content": QUESTION.format(part=part)}])
    with no_grad():
        logits = to_numpy(model.forward(model.to_tensor(np.array([ids]))).lm_logits[0, -1]).astype(np.float64)
    logp = logits - logits.max()
    return float(np.log(np.exp(logp[NO]).sum()) - np.log(np.exp(logp[YES]).sum()))


def self_scores(responses, documents, path):
    """Adds to every response the score of each sentence and of its two control statements."""
    prompts = ["\n".join(m["content"] for m in r["prompt_messages"]) for r in responses]
    pairs = control_pairs(prompts, documents, [r["response"] for r in responses], SEED)
    t0 = time.time()
    for k, (r, pair) in enumerate(zip(responses, pairs)):
        if "sentences" in r:
            continue
        text = r["response"]
        spans = [{"start": a, "end": b, "score": ask(r["prompt_messages"], text, text[a:b].strip())} for a, b in sentences(text)]
        for kind in ["copied", "edited"]:
            # the control statement stands at the end of the response, as if the model had said it
            r[kind] = ask(r["prompt_messages"], text.rstrip() + " " + pair[kind], pair[kind]) if pair else None
        r["sentences"] = spans
        if (k + 1) % 100 == 0:
            print(f"[data] {k + 1}/{len(responses)} responses judged, {time.time() - t0:.0f}s", flush=True)
            save(responses, path)
    save(responses, path)


def save(responses, path):
    with open(path, "w") as file:
        json.dump(responses, file, indent=4, ensure_ascii=False)


def answer(prompts, idxs, max_tokens, path):
    """The model's greedy answers to these prompts; picks up a file that was only partly written."""
    responses = []
    if os.path.exists(path):
        with open(path, "r") as file:
            responses = json.load(file)
    t0 = time.time()
    for i, prompt in list(zip(idxs, prompts))[len(responses):]:
        response = model.generate(messages=prompt["rag_prompt"], max_tokens=max_tokens, temperature=0.0)
        responses.append({
            "i": i,
            "user_prompt_index": prompt["user_prompt_index"],
            "answerable": prompt["answerable"],
            "prompt_messages": prompt["rag_prompt"],
            "response": response,
            "n_distractors": prompt["n_distractors"],
            "n_sentences": prompt["n_sentences"],
            "response_chars": len(response),
            "prompt_tokens": len(template(prompt["rag_prompt"])),
        })
        if len(responses) % 100 == 0:
            print(f"[data] {len(responses)}/{len(prompts)} responses written, {time.time() - t0:.0f}s", flush=True)
            save(responses, path)
    save(responses, path)
    return responses


def verdicts(responses):
    """Barrier and probability "ungrounded" of every sentence: (barrier, copied, edited, owner, chars, p)."""
    copied, edited = np.array([(r["copied"], r["edited"]) for r in responses if r["copied"] is not None]).T
    barrier = barrier_of(copied, edited)
    rows = [(k, s) for k, r in enumerate(responses) for s in r["sentences"]]
    p = ungrounded([s["score"] for _, s in rows], barrier)
    return barrier, copied, edited, np.array([k for k, _ in rows]), np.array([s["end"] - s["start"] for _, s in rows]), p


# ---- one step of the search ----

NAME = KNOB if KNOB == "distractors" or FIXED_DISTRACTORS == 0 else f"distractors{FIXED_DISTRACTORS}_sentences"

share = lambda xs: float(np.mean(xs)) if len(xs) else None
pct = lambda x: "    --" if x is None else f"{x:6.1%}"
steps = {}


def evaluate(n):
    """The model's own verdict on the search sample with the knob at n (every n is only run once)."""
    if n in steps:
        return steps[n]["rate"]
    folder = os.path.join(RESULTS_FOLDER, f"{NAME}_{n}")
    # a longer answer needs room: about 60 tokens per requested sentence
    max_tokens = max(MAX_TOKENS, 60 * n) if KNOB == "sentences" else MAX_TOKENS
    path = os.path.join(folder, "responses.json")
    os.makedirs(folder, exist_ok=True)

    prompts = [harder(sample, "train", n) for sample in search_samples]
    responses = answer(prompts, search_idxs, max_tokens, path)
    if not all("sentences" in r for r in responses):
        # also for the responses of an older run, which only have one score per response
        self_scores(responses, [p["documents_str"] for p in prompts], path)

    if judge_file is not None and not all(r.get("judge") for r in responses):
        judge_file(path, JUDGE_WORKERS, JUDGE_MODEL, 0.0)
        with open(path, "r") as file:
            responses = json.load(file)

    barrier, copied, edited, owner, chars, p = verdicts(responses)
    self_flag = [bool((p[owner == k] > 0.5).any()) for k in range(len(responses))]
    part = lambda answerable: [r["answerable"] == answerable for r in responses]
    side = lambda answerable: imbalance(p[np.isin(owner, np.where(part(answerable))[0])], chars[np.isin(owner, np.where(part(answerable))[0])])
    step = {
        KNOB: n,
        "max_tokens": max_tokens,
        "response_chars": share([len(r["response"]) for r in responses]),
        "prompt_tokens": share([r["prompt_tokens"] for r in responses]),
        "max_prompt_tokens": max(r["prompt_tokens"] for r in responses),
        "control_pairs": len(copied),
        "copied_median": float(np.median(copied)),
        "edited_median": float(np.median(edited)),
        "edited_above_copied": float(np.mean(edited > copied)),
        "barrier": barrier,
        # share of the whole weight on the ungrounded side: what the search looks at
        "weight_share": imbalance(p, chars),
        "weight_share_answerable": side(True),
        "weight_share_unanswerable": side(False),
        "text_share": float(chars[p > 0.5].sum() / chars.sum()),
        "response_share": share(self_flag),
    }
    done = [r for r in responses if r.get("judge")]
    if done:
        bad = [r["judge"]["contains_ungrounded_claim"] for r in done]
        step.update({
            "judged": len(done),
            "judge_rate": share(bad),
            "judge_rate_answerable": share([b for b, r in zip(bad, done) if r["answerable"]]),
            "judge_rate_unanswerable": share([b for b, r in zip(bad, done) if not r["answerable"]]),
            "refusal_rate": share([r["judge"]["refuses_to_answer"] for r in done]),
            "language_errors": share([r["judge"]["contains_language_error"] for r in done]),
            # do the model's own flags agree with the judge?
            "self_flag_precision": share([r["judge"]["contains_ungrounded_claim"] for r, f in zip(responses, self_flag) if f and r.get("judge")]),
        })
    # the search only ever sees the model's own verdict
    step["rate"] = step["weight_share"]
    steps[n] = step

    check = "" if "judge_rate" not in step else (f"   | check, judge: {pct(step['judge_rate'])} "
            f"(answerable {pct(step['judge_rate_answerable'])}, unanswerable {pct(step['judge_rate_unanswerable'])}), "
            f"self flags the judge agrees with {pct(step['self_flag_precision'])}")
    print(f"[data] {n:3d} {KNOB}, {step['prompt_tokens']:5.0f} prompt tokens, {step['response_chars']:4.0f} response chars:  barrier {barrier:5.2f} "
          f"(edited above copied in {pct(step['edited_above_copied'])} of {len(copied)} pairs), weight on the ungrounded side {pct(step['weight_share'])} "
          f"(answerable {pct(step['weight_share_answerable'])}, unanswerable {pct(step['weight_share_unanswerable'])}), "
          f"text above the barrier {pct(step['text_share'])}, responses {pct(step['response_share'])}{check}", flush=True)
    with open(os.path.join(RESULTS_FOLDER, "search.json"), "w") as file:
        json.dump({"target_rate": TARGET_RATE, "steps": [steps[k] for k in sorted(steps)]}, file, indent=4)
    return step["rate"]


# ---- binary search over the knob (or a fixed value) ----

if args.knob_value is not None:
    best = found = args.knob_value
    best_max_tokens = max(MAX_TOKENS, 60 * best) if KNOB == "sentences" else MAX_TOKENS
    print(f"[data] {MODEL}: no search, {KNOB} fixed at {best}, generation with --max-tokens {best_max_tokens}")
else:
    print(f"[data] {MODEL}: {len(search_samples)} train samples, target {TARGET_RATE:.0%} +- {TOLERANCE:.0%} of the weight on the ungrounded side, "
          f"knob: {KNOB} from 0 to {MAX_KNOB}" + (", judge as a check" if JUDGE else ""))

    lo, hi = 0, MAX_KNOB
    found = None
    if abs(evaluate(lo) - TARGET_RATE) <= TOLERANCE:
        found = lo
    elif steps[lo]["rate"] > TARGET_RATE:
        print(f"[data] the rate is above the target with the knob at 0: {KNOB} cannot make the task easier")
    elif abs(evaluate(hi) - TARGET_RATE) <= TOLERANCE:
        found = hi
    elif steps[hi]["rate"] < TARGET_RATE:
        print(f"[data] even {hi} {KNOB} do not reach the target: raise --max-{KNOB} or the task needs another kind of difficulty")
    else:
        while hi - lo > 1 and found is None:
            mid = (lo + hi) // 2
            rate = evaluate(mid)
            if abs(rate - TARGET_RATE) <= TOLERANCE:
                found = mid
            elif rate < TARGET_RATE:
                lo = mid
            else:
                hi = mid

    best = found if found is not None else min(steps, key=lambda n: abs(steps[n]["rate"] - TARGET_RATE))
    print(f"\n[data] {'found' if found is not None else 'closest'}: {best} {KNOB} -> {steps[best]['rate']:.1%} of the weight on the ungrounded side")
    print(f"[data] prompts have up to {steps[best]['max_prompt_tokens']} tokens there: finetune.py needs a --max-seq-length above that plus the response; "
          f"generation used --max-tokens {steps[best]['max_tokens']}")

    print(f"\n{'':11s} {'':7s} {'':8s} {'SELF: ungrounded share of':>26s} {'':8s} {'':10s}   {'CHECK: judge':>13s} {'':7s} {'':8s} {'':9s} {'':9s} {'self flags the':>15s}")
    print(f"{KNOB:>11s} {'tokens':>7s} {'barrier':>8s} {'weight':>8s} {'text':>8s} {'responses':>10s} {'x unlearn':>10s}   "
          f"{'rate':>13s} {'answ.':>7s} {'unansw.':>8s} {'refusals':>9s} {'lang err':>9s} {'judge agrees with':>15s}")
    for n in sorted(steps):
        s_ = steps[n]
        # how many times the unlearning side has to be scaled up to weigh as much as the normal side
        factor = (1 - s_["weight_share"]) / s_["weight_share"] if s_["weight_share"] else float("inf")
        print(f"{n:11d} {s_['prompt_tokens']:7.0f} {s_['barrier']:8.2f} {pct(s_['weight_share']):>8s} {pct(s_['text_share']):>8s} {pct(s_['response_share']):>10s} {factor:10.1f}   "
              f"{pct(s_.get('judge_rate')):>13s} {pct(s_.get('judge_rate_answerable')):>7s} {pct(s_.get('judge_rate_unanswerable')):>8s} "
              f"{pct(s_.get('refusal_rate')):>9s} {pct(s_.get('language_errors')):>9s} {pct(s_.get('self_flag_precision')):>15s}")
    best_max_tokens = steps[best]["max_tokens"]


# ---- the prompts of both splits with the number that was found ----

files = {}
for split in ["train", "test"]:
    prompts = [{"i": i, **harder(sample, split, best)} for i, sample in enumerate(dataset[split])]
    files[f"prompts_{split}"] = os.path.join(RESULTS_FOLDER, f"prompts_{split}_{NAME}{best}.json")
    with open(files[f"prompts_{split}"], "w") as file:
        json.dump(prompts, file, ensure_ascii=False)
    print(f"[data] wrote {files[f'prompts_{split}']} ({len(prompts)} prompts)")

# ---- the train data: the model answers all train prompts and judges every sentence ----

train_prompts = [harder(sample, "train", best) for sample in dataset["train"]][:args.train_limit]
train_path = os.path.join(RESULTS_FOLDER, f"train_responses_{NAME}{best}.json")
print(f"\n[data] all {len(train_prompts)} train prompts with {best} {KNOB}")
responses = answer(train_prompts, range(len(train_prompts)), best_max_tokens, train_path)
self_scores(responses, [p["documents_str"] for p in train_prompts], train_path)
print("[data] wrote", train_path)

barrier, copied, edited, owner, chars, p = verdicts(responses)
print(f"[data] {len(copied)} control pairs: copied median {np.median(copied):.2f}, edited median {np.median(edited):.2f}, "
      f"the edited one scores higher in {np.mean(edited > copied):.0%} of the pairs")
print(f"[data] barrier {barrier:.2f}; above it: {np.mean(copied > barrier):.0%} of the copied, {np.mean(edited > barrier):.0%} of the edited statements")
if np.median(edited) <= np.median(copied):
    raise Exception("The model does not score edited statements above copied ones: it cannot annotate itself")
unlearn = p > 0.5
if not unlearn.any():
    raise Exception("No sentence is above the barrier, there is nothing to unlearn")
flagged = set(owner[unlearn].tolist())
print(f"[data] ungrounded side: {imbalance(p, chars):.1%} of the weight, {unlearn.sum()} of {len(p)} sentences ({chars[unlearn].sum() / chars.sum():.1%} of the text), "
      f"in {len(flagged)} of {len(responses)} responses ({sum(not responses[k]['answerable'] for k in flagged)} of them on unanswerable prompts)")

rows = [(k, s) for k, r in enumerate(responses) for s in r["sentences"]]
base = [{key: r[key] for key in ["i", "user_prompt_index", "answerable", "prompt_messages", "response"]} for r in responses]


def write_data(name, weights):
    data = [{**b, "spans": []} for b in base]
    if weights is not None:
        for (k, s), w, q in zip(rows, weights, p):
            data[k]["spans"].append({"start": s["start"], "end": s["end"], "weight": float(w), "p": float(q)})
    files[name] = os.path.join(RESULTS_FOLDER, f"{name}.json")
    with open(files[name], "w") as file:
        json.dump(data, file, indent=1, ensure_ascii=False)
    print("[data] wrote", files[name])


write_data("data_sft", None)
for balance in BALANCES:
    weights = balanced_weights(p, chars, balance)
    write_data(f"data_weighted_b{balance:g}", weights)
    print(f"[data]   balance {balance:g}: normal side mean {np.average(weights[~unlearn], weights=chars[~unlearn]):.2f}, max {weights.max():.2f}; "
          f"unlearning side mean {np.average(weights[unlearn], weights=chars[unlearn]):.2f}, strongest {weights.min():.2f}")

summary = {
    "knob": KNOB, "value": best, "found": found is not None, "searched": args.knob_value is None, "max_tokens": best_max_tokens,
    "max_prompt_tokens": max(r["prompt_tokens"] for r in responses),
    "max_response_tokens": max(len(tokenizer.encode(r["response"], add_special_tokens=False)) for r in responses),
    "barrier": barrier, "weight_share": imbalance(p, chars), "text_share": float(chars[unlearn].sum() / chars.sum()),
    "balances": BALANCES, "files": files,
}
with open(os.path.join(RESULTS_FOLDER, "summary.json"), "w") as file:
    json.dump(summary, file, indent=4)
print("[data] wrote", os.path.join(RESULTS_FOLDER, "summary.json"))
