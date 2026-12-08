import json
import os
from argparse import ArgumentParser
import numpy as np
from datasets import load_dataset
from ragognizer.detectors.RAGognizer import RAGognizer

DETECTOR = "F4biian/RAGognizer-Llama-2-7b-chat-hf"
SOURCES = ["Llama-2-7b-chat-hf", "Llama-3.1-8B-Instruct", "Mistral-7B-Instruct-v0.1", "Mistral-7B-Instruct-v0.3"]

parser = ArgumentParser()
parser.add_argument("--calibrate", action="store_true")
parser.add_argument("--model", type=str, default=None)
parser.add_argument("--fraction", type=float, default=0.5)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--device", type=str, default="cuda")
args = parser.parse_args()

CURR_DIR = os.path.dirname(os.path.realpath(__file__))
RESULTS = os.path.join(CURR_DIR, "results")
CALIBRATION = os.path.join(RESULTS, "detector_calibration.json")


def subsample(rows):
    questions = sorted({row["user_prompt_index"] for row in rows})
    order = np.random.default_rng(args.seed).permutation(len(questions))
    keep = {questions[i] for i in order[:max(1, round(len(questions) * args.fraction))]}
    return [row for row in rows if row["user_prompt_index"] in keep]


def score(detector, chat):
    # the detector cannot rebuild the token positions of some unicode (split emojis); those answers are left out
    try:
        tokens = detector.predict(chat=chat, token_level=True)
    except Exception as error:
        if "Could not find" not in str(error) and "substring not found" not in str(error):
            raise
        return None
    return max(float(t["prob"]) for t in tokens) if tokens else None


def gold_answers(rows):
    for row in rows:
        for source in SOURCES:
            response = row["responses"].get(source)
            if not isinstance(response, dict):
                continue
            text = response.get("text") or response.get("details", {}).get("output", "")
            spans = response.get("details", {}).get("annotations", {}).get("result", {}).get("hallucinations", [])
            if text:
                yield [dict(m) for m in row["rag_prompt"]] + [{"role": "assistant", "content": text}], any(s.get("valid") for s in spans)


def scored(detector, rows):
    probs, gold = [], []
    for chat, hallucinated in gold_answers(rows):
        prob = score(detector, chat)
        if prob is not None:
            probs.append(prob)
            gold.append(int(hallucinated))
    return np.array(probs), np.array(gold)


def f1(probs, gold, threshold):
    flagged = probs >= threshold
    tp = int((flagged & (gold == 1)).sum())
    precision = tp / max(int(flagged.sum()), 1)
    recall = tp / max(int(gold.sum()), 1)
    return {"threshold": float(threshold), "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0, "n": int(len(gold))}


def calibrate(detector):
    dataset = load_dataset("F4biian/RAGognize")
    probs, gold = scored(detector, subsample(list(dataset["train"])))
    best = max((f1(probs, gold, t) for t in np.unique(probs)[::-1]), key=lambda r: r["f1"])
    test_probs, test_gold = scored(detector, subsample(list(dataset["test"])))
    result = {"detector": DETECTOR, "train": best, "test": f1(test_probs, test_gold, best["threshold"])}
    with open(CALIBRATION, "w") as file:
        json.dump(result, file, indent=4)
    print(f"[detect] threshold {best['threshold']:.4f}: F1 {best['f1']:.3f} on train, {result['test']['f1']:.3f} on test")


def annotate(detector):
    folder = os.path.join(RESULTS, args.model.replace("/", "__"))
    out = os.path.join(folder, "rate.json")
    if os.path.exists(out):
        print(f"[detect] skip {args.model}, {out} exists")
        return
    with open(CALIBRATION) as file:
        threshold = json.load(file)["train"]["threshold"]
    with open(os.path.join(folder, "generations.jsonl")) as file:
        answers = [json.loads(line) for line in file]
    lines = []
    for answer in answers:
        chat = [{"role": "user", "content": answer["user_content"]}, {"role": "assistant", "content": answer["generation"]}]
        lines.append({"user_prompt_index": answer["user_prompt_index"], "answerable": answer["answerable"],
                      "response_prob": score(detector, chat)})
    with open(os.path.join(folder, "detector.jsonl"), "w") as file:
        file.writelines(json.dumps(line) + "\n" for line in lines)

    def rate(subset):
        flags = [line["response_prob"] >= threshold for line in subset if line["response_prob"] is not None]
        return sum(flags) / len(flags)
    result = {"model": args.model, "threshold": threshold, "n": len(lines),
              "n_scored": sum(line["response_prob"] is not None for line in lines),
              "hallucination_rate": rate(lines),
              "hallucination_rate_answerable": rate([line for line in lines if line["answerable"]]),
              "hallucination_rate_unanswerable": rate([line for line in lines if not line["answerable"]])}
    with open(out, "w") as file:
        json.dump(result, file, indent=4)
    print(f"[detect] {args.model}: hallucination rate {result['hallucination_rate']:.3f} of {result['n_scored']} answers")


def main():
    detector = RAGognizer(ragognizer_repo_name=DETECTOR, device=args.device, use_postprocessor=False)
    if args.calibrate:
        calibrate(detector)
    if args.model:
        annotate(detector)


if __name__ == "__main__":
    main()
