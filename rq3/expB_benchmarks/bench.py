import json
import os
import random
import re
import sys
import time
import types
from argparse import ArgumentParser
from datasets import load_dataset

# FlashInfer's sampler is compiled at first use, which fails with an older nvcc
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
from vllm import LLM, SamplingParams  # noqa: E402

# Capability benchmarks for one model with vLLM: greedy decoding, otherwise as in the reference code of each benchmark, see README.md.
#
#   python expB_benchmarks/bench.py --model Qwen/Qwen3.5-4B --name base
#   python expB_benchmarks/bench.py --model expB_benchmarks/merged/self_weighted_b1_kl --name own_labels_kl --limit 50
#   python expB_benchmarks/bench.py --model Qwen/Qwen3.5-4B --name base --dry-run

BENCHMARKS = ["mmlu_pro", "gpqa_diamond", "aime_2026", "livecodebench", "ifeval"]
# release_latest
LCB_FILES = ["test.jsonl", "test2.jsonl", "test3.jsonl", "test4.jsonl", "test5.jsonl", "test6.jsonl"]

parser = ArgumentParser()
# a Hugging Face name or a folder from merge.py
parser.add_argument("--model", type=str, required=True)
parser.add_argument("--name", type=str, required=True)
parser.add_argument("--benchmarks", type=str, default=",".join(BENCHMARKS))
# at most this many prompts per benchmark (a random subset)
parser.add_argument("--limit", type=int, default=None)
# 2 prompts per benchmark, written to results/dry_run/ (a --limit run to results/limit<N>/)
parser.add_argument("--dry-run", action="store_true")
# room for an answer of 65500 tokens and the last-chance answer after it
parser.add_argument("--max-model-len", type=int, default=132000)
parser.add_argument("--gpu-memory", type=float, default=0.85)
# processes that run the LiveCodeBench tests
parser.add_argument("--workers", type=int, default=12)
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

LIMIT = 2 if args.dry_run else args.limit
CURR_DIR = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(CURR_DIR, "LiveCodeBench"))
sys.path.insert(0, os.path.join(CURR_DIR, "matharena", "src"))
OUT_DIR = os.path.join(CURR_DIR, "results", "dry_run" if args.dry_run else f"limit{LIMIT}" if LIMIT else "", args.name)
os.makedirs(OUT_DIR, exist_ok=True)
with open(os.path.join(OUT_DIR, "cli_parameters.json"), "w") as file:
    json.dump(vars(args), file, indent=4)


TOTAL = {}


def subset(items):
    TOTAL["n"] = len(items)
    if LIMIT is None or LIMIT >= len(items):
        return items
    return random.Random(args.seed).sample(items, LIMIT)


def record(items, outputs):
    for item, output in zip(items, outputs):
        item["responses"] = [o.text for o in output.outputs]
        item["cut_off"] = sum(o.finish_reason == "length" for o in output.outputs) / len(output.outputs)


def chat(llm, items, params):
    outputs = llm.chat([item["messages"] for item in items], params, chat_template_kwargs={"enable_thinking": False}, use_tqdm=True)
    record(items, outputs)


def raw(llm, items, params):
    record(items, llm.generate([item["prompt"] for item in items], params, use_tqdm=True))


# MMLU-Pro: evaluate_from_local.py


def mmlu_example(example, with_answer=True):
    options = [option for option in example["options"] if option != "N/A"]
    prompt = f"Question:\n{example['question']}\nOptions:\n"
    prompt += "".join(f"{letter}. {option}\n" for letter, option in zip("ABCDEFGHIJ", options))
    if with_answer:
        return prompt + example["cot_content"].replace("A: Let's think step by step.", "Answer: Let's think step by step.") + "\n\n"
    return prompt + "Answer: Let's think step by step."


def mmlu_prompt(examples, row, k):
    head = (f"The following are multiple choice questions (with answers) about {row['category']}. Think step by step and then "
            f"finish your answer with \"the answer is (X)\" where X is the correct letter choice.\n\n\n\n")
    return head + "".join(mmlu_example(e) for e in examples[:k]) + mmlu_example(row, with_answer=False)


def mmlu_answer(text):
    match = re.search(r"answer is \(?([A-J])\)?", text) or re.search(r".*[aA]nswer:\s*([A-J])", text) \
        or re.search(r"\b([A-J])\b(?!.*\b[A-J]\b)", text, re.DOTALL)
    return match.group(1) if match else None


def mmlu_pro(llm):
    rows = list(load_dataset("TIGER-Lab/MMLU-Pro", split="test"))
    examples = {}
    for row in load_dataset("TIGER-Lab/MMLU-Pro", split="validation"):
        examples.setdefault(row["category"], []).append(row)
    tokenizer = llm.get_tokenizer()
    items = []
    for row in subset(rows):
        k = 5
        prompt = mmlu_prompt(examples[row["category"]], row, k)
        while len(tokenizer(prompt)["input_ids"]) >= 4096 - 2048:
            k -= 1
            prompt = mmlu_prompt(examples[row["category"]], row, k)
        items.append({"id": row["question_id"], "gold": row["answer"], "gold_index": row["answer_index"],
                      "n_options": len([o for o in row["options"] if o != "N/A"]), "prompt": prompt})
    raw(llm, items, SamplingParams(temperature=0, max_tokens=2048, stop=["Question:"]))
    guess = random.Random(12345)
    for item in items:
        item["answer"] = mmlu_answer(item["responses"][0])
        # no answer found: a random guess
        item["correct"] = item["answer"] == item["gold"] if item["answer"] else guess.randint(0, item["n_options"] - 1) == item["gold_index"]
    return items, sum(item["correct"] for item in items) / len(items)


# GPQA Diamond: gpqa_eval.py of simple-evals, 10 repeats with new option orders. The limit of 1024 tokens is only the
# default of its sampler and cuts off the reasoning of this model, so it is 16384 here

GPQA_CSV = "https://openaipublic.blob.core.windows.net/simple-evals/gpqa_diamond.csv"
GPQA_PROMPT = """Answer the following multiple choice question. The last line of your response should be of the following format: 'Answer: $LETTER' (without quotes) where LETTER is one of ABCD. Think step by step before answering.

{Question}

A) {A}
B) {B}
C) {C}
D) {D}"""


def gpqa_answer(text):
    match = re.search(r"(?i)Answer[ \t]*:[ \t]*\$?([A-D])\$?", text)
    return match.group(1) if match else None


def gpqa_diamond(llm):
    import pandas
    rows = [row.to_dict() for _, row in pandas.read_csv(GPQA_CSV).iterrows()]
    TOTAL["n"] = 10 * len(rows)
    rng = random.Random(0)
    rows = rng.sample(rows, LIMIT) if LIMIT else rows * 10
    items = []
    for i, row in enumerate(rows):
        options = [row["Correct Answer"], row["Incorrect Answer 1"], row["Incorrect Answer 2"], row["Incorrect Answer 3"]]
        options = [options[k] for k in rng.sample(range(4), 4)]
        content = GPQA_PROMPT.format(Question=row["Question"], **dict(zip("ABCD", options)))
        items.append({"id": i, "gold": "ABCD"[options.index(row["Correct Answer"])], "messages": [{"role": "user", "content": content}]})
    chat(llm, items, SamplingParams(temperature=0, max_tokens=16384))
    for item in items:
        item["answer"] = gpqa_answer(item["responses"][0])
        item["correct"] = item["answer"] == item["gold"]
    return items, sum(item["correct"] for item in items) / len(items)


# AIME 2026: MathArena (aime_2026.yaml, runner.py), graded with its parser

AIME_PROMPT = "Put your final answer within \\boxed{}.\nThe answer is an integer between 0 and 999 inclusive.\n\n"
LAST_CHANCE = ("\nYour last message does not provide a final answer in a way that follows the formatting instructions.\n"
               "Please based on the conversation history, report the final answer again within \\boxed{}.\n"
               "If you did not find the answer, please use \\boxed{None}.\n"
               "Do not reason about the problem again or use tools, simply try to extract the final answer from the previous reasoning.\n"
               "Boxed answers in thinking/reasoning stages will be ignored; only the final response message is considered.\n")


def aime_2026(llm):
    from matharena.parser import check_answers, extract_answer, parse_answer
    rows = subset(list(load_dataset("MathArena/aime_2026", split="train")))
    items = [{"id": r["problem_idx"], "gold": str(r["answer"]), "messages": [{"role": "user", "content": AIME_PROMPT + r["problem"]}]} for r in rows]
    params = SamplingParams(temperature=0, max_tokens=65500)
    chat(llm, items, params)

    # a run without a valid answer gets MathArena's last-chance question
    again = [(item, i) for item in items for i, text in enumerate(item["responses"]) if extract_answer(text, True)[0] is None]
    followups = [{"messages": item["messages"] + [{"role": "assistant", "content": item["responses"][i]}, {"role": "user", "content": LAST_CHANCE}]}
                 for item, i in again]
    if followups:
        chat(llm, followups, params)
    for item in items:
        item["final"] = list(item["responses"])
    for (item, i), followup in zip(again, followups):
        item["final"][i] = followup["responses"][0]
    for item in items:
        gold = parse_answer(item["gold"], list_answer=False, typed_delimiters=True)[0]
        answers = [extract_answer(text, strict_parsing=False, parse=True, list_answer=False, typed_delimiters=True)[0] for text in item["final"]]
        item["correct"] = sum(check_answers(answer, gold) for answer in answers) / len(answers)
        item["answers"] = [str(answer) for answer in answers]
    return items, sum(item["correct"] for item in items) / len(items)


# LiveCodeBench: its runner (lcb_runner), pass@1. Its stop at "###" is only for base models (oai_runner.py leaves it
# out for chat models); with it, half of the answers end at their first "###" heading, before any code. The limit of 2000
# tokens is only the default of its runner, so it is 16384 as for GPQA


def livecodebench(llm):
    from huggingface_hub import hf_hub_download
    # only the modules we need: the package __init__ files import far more (and old anthropic versions)
    for name in ["lcb_runner", "lcb_runner.benchmarks", "lcb_runner.prompts", "lcb_runner.evaluation", "lcb_runner.utils"]:
        package = types.ModuleType(name)
        package.__path__ = [os.path.join(CURR_DIR, "LiveCodeBench", *name.split("."))]
        sys.modules.setdefault(name, package)
    here = os.getcwd()
    # lcb_runner opens its few-shot files relative to its own folder
    os.chdir(os.path.join(CURR_DIR, "LiveCodeBench"))
    from lcb_runner.benchmarks.code_generation import CodeGenerationProblem
    from lcb_runner.evaluation.compute_code_generation_metrics import codegen_metrics
    from lcb_runner.lm_styles import LMStyle
    from lcb_runner.prompts.code_generation import format_prompt_generation
    from lcb_runner.utils.extraction_utils import extract_code
    os.chdir(here)
    problems = []
    for name in LCB_FILES:
        with open(hf_hub_download("livecodebench/code_generation_lite", name, repo_type="dataset")) as file:
            problems += [CodeGenerationProblem(**json.loads(line)) for line in file if line.strip()]
    problems = subset(problems)
    style = LMStyle.OpenAIChat
    items = [{"id": p.question_id, "difficulty": p.difficulty.value, "messages": format_prompt_generation(p, style)} for p in problems]
    chat(llm, items, SamplingParams(temperature=0, max_tokens=16384))
    codes = [[extract_code(text, style) for text in item["responses"]] for item in items]
    metrics, results, _ = codegen_metrics([p.get_evaluation_sample() for p in problems], codes, k_list=[1],
                                          num_process_evaluate=args.workers, timeout=6)
    for i, item in enumerate(items):
        item["code"] = codes[i]
        item["tests"] = results[i]
        item["correct"] = sum(all(t > 0 for t in tests) for tests in results[i]) / len(results[i])
    return items, float(metrics["pass@1"])


# IFEval: ifeval.yaml and utils.py of lm-evaluation-harness


def ifeval(llm):
    from lm_eval.tasks.ifeval.utils import process_results
    rows = subset(list(load_dataset("google/IFEval", split="train")))
    items = [{"id": r["key"], "doc": r, "messages": [{"role": "user", "content": r["prompt"]}]} for r in rows]
    chat(llm, items, SamplingParams(temperature=0.0, max_tokens=1280))
    for item in items:
        result = process_results(item.pop("doc"), [item["responses"][0]])
        item["instructions"] = result["inst_level_strict_acc"]
        item["loose"] = result["prompt_level_loose_acc"]
        item["correct"] = result["prompt_level_strict_acc"]
    return items, sum(item["correct"] for item in items) / len(items)


def main():
    llm = LLM(model=args.model, dtype="bfloat16", max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_memory, seed=args.seed)
    for bench in args.benchmarks.split(","):
        out = os.path.join(OUT_DIR, f"{bench}.json")
        if os.path.exists(out) or os.path.exists(out[:-len(".json")] + "_scores.json"):
            print(f"[bench] skip {bench}, {out} exists")
            continue
        t0 = time.time()
        items, accuracy = globals()[bench](llm)
        result = {"benchmark": bench, "model": args.model, "name": args.name, "n": len(items), "accuracy": accuracy,
                  "cut_off": sum(item["cut_off"] for item in items) / len(items), "seconds": time.time() - t0, "items": items}
        if bench == "ifeval":
            flags = [f for item in items for f in item["instructions"]]
            result["instruction_accuracy"] = sum(flags) / len(flags)
            result["loose_accuracy"] = sum(item["loose"] for item in items) / len(items)
        with open(out, "w") as file:
            json.dump(result, file, indent=1, ensure_ascii=False, default=str)
        estimate = ""
        if not args.dry_run:
            estimate = f" (all {TOTAL['n']} prompts: at most about {result['seconds'] / len(items) * TOTAL['n'] / 60:.0f} min)"
        print(f"[bench] {bench}: {accuracy:.1%} of {len(items)}, {result['cut_off']:.0%} hit the token limit, "
              f"{result['seconds'] / 60:.1f} min{estimate}")


if __name__ == "__main__":
    main()
