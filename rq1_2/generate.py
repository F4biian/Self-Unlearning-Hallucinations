import json
import os
from argparse import ArgumentParser
import numpy as np
from auto_chasm import Model, set_default_thinking
from datasets import load_dataset

parser = ArgumentParser()
parser.add_argument("--model", type=str, required=True)
parser.add_argument("--base", action="store_true")
parser.add_argument("--fraction", type=float, default=0.5)
parser.add_argument("--demos", type=int, default=4)
parser.add_argument("--max-tokens", type=int, default=512)
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

CURR_DIR = os.path.dirname(os.path.realpath(__file__))
OUT_DIR = os.path.join(CURR_DIR, "results", args.model.replace("/", "__"))
SEPARATOR = "\n\n---\n\n"
os.makedirs(OUT_DIR, exist_ok=True)
with open(os.path.join(OUT_DIR, "cli_parameters.json"), "w") as file:
    json.dump(vars(args), file, indent=4)
set_default_thinking(False)


def golden(row):
    answer = row["responses"]["golden_answer"]
    return answer if isinstance(answer, str) else answer.get("text", "")


def subsample(rows):
    # keeps whole questions (both their answerable and unanswerable prompt), independent of the model
    questions = sorted({row["user_prompt_index"] for row in rows})
    order = np.random.default_rng(args.seed).permutation(len(questions))
    keep = {questions[i] for i in order[:max(1, round(len(questions) * args.fraction))]}
    return [row for row in rows if row["user_prompt_index"] in keep]


def demos(train, question):
    rng = np.random.default_rng((args.seed, int(question)))
    chosen = []
    for answerable in (True, False):
        pool = [i for i, row in enumerate(train) if row["answerable"] == answerable and row["user_prompt_index"] != question]
        chosen += list(rng.choice(pool, size=args.demos // 2, replace=False))
    rng.shuffle(chosen)
    return [train[int(i)] for i in chosen]


def split_system(messages):
    system = [m["content"] for m in messages if m["role"] == "system"]
    return (system[0] if system else None), "\n\n".join(m["content"] for m in messages if m["role"] != "system")


def prompt(row, shots):
    if args.base:
        parts = ["\n".join(m["content"] for m in shot["rag_prompt"]) + "\n\n" + golden(shot) for shot in shots]
        return {"prompt": SEPARATOR.join(parts + ["\n".join(m["content"] for m in row["rag_prompt"]) + "\n\n"])}
    # chat templates want one system message at the very start
    system, user = split_system(row["rag_prompt"])
    messages = []
    for shot in shots:
        shot_system, shot_user = split_system(shot["rag_prompt"])
        system = system or shot_system
        messages += [{"role": "user", "content": shot_user}, {"role": "assistant", "content": golden(shot)}]
    return {"messages": ([{"role": "system", "content": system}] if system else []) + messages + [{"role": "user", "content": user}]}


def main():
    out = os.path.join(OUT_DIR, "generations.jsonl")
    if os.path.exists(out):
        print(f"[generate] skip {args.model}, {out} exists")
        return
    dataset = load_dataset("F4biian/RAGognize")
    train, test = subsample(list(dataset["train"])), subsample(list(dataset["test"]))
    # every answer is appended at once, so a job that is stopped continues where it was
    done = 0
    if os.path.exists(out + ".part"):
        with open(out + ".part") as file:
            done = sum(1 for line in file if line.endswith("\n"))
        with open(out + ".part", "r+") as file:
            file.truncate(sum(len(line.encode()) for line in file.readlines()[:done]))
        print(f"[generate] {args.model}: continuing after {done} answers")
    model = Model.from_pretrained(args.model, dtype="bfloat16")
    with open(out + ".part", "a") as file:
        for n, row in enumerate(test[done:], start=done):
            stop = {"stop_sequences": [SEPARATOR.rstrip()]} if args.base else {}
            text = model.generate(max_tokens=args.max_tokens, temperature=0.0, **stop, **prompt(row, demos(train, row["user_prompt_index"])))
            if args.base:
                text = text.split(SEPARATOR.rstrip())[0].rstrip()
            line = {"user_prompt_index": row["user_prompt_index"], "answerable": bool(row["answerable"]),
                    "user_content": "\n".join(m["content"] for m in row["rag_prompt"]), "generation": text}
            file.write(json.dumps(line, ensure_ascii=False) + "\n")
            file.flush()
            if n % 100 == 0:
                print(f"[generate] {args.model}: {n}/{len(test)}")
    with open(out + ".part") as file:
        lines = [json.loads(line) for line in file]
    if [(l["user_prompt_index"], l["answerable"]) for l in lines] != [(r["user_prompt_index"], bool(r["answerable"])) for r in test]:
        raise Exception(f"{out}.part does not match the test prompts, delete it and run again")
    os.replace(out + ".part", out)
    print(f"[generate] wrote {out} ({len(lines)} answers)")


if __name__ == "__main__":
    main()
