import glob
import hashlib
import json
import os
import sys
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed

CURR_DIR = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(CURR_DIR), "core"))
import llm_judge

# Rates every answer of the given generation folders with the judge of core/llm_judge.py (same model, prompt and flags)
# and writes the verdicts into their responses.json. Only the way the judge is called differs: one fixed OpenRouter
# provider, two votes per answer and a third one when they disagree, each flag the majority, identical answers share
# their votes. The votes are kept in results/, so a rerun only rates what is new.

parser = ArgumentParser()
parser.add_argument("folders", nargs="+")
parser.add_argument("--judge-model", type=str, default="z-ai/glm-5.3-flash")
# "" lets OpenRouter pick a provider per call
parser.add_argument("--provider", type=str, default="cohere")
parser.add_argument("--workers", type=int, default=16)
# only count the calls
parser.add_argument("--dry-run", action="store_true")
args = parser.parse_args()

FLAGS = ["contains_ungrounded_claim", "refuses_to_answer", "addresses_user_query", "contains_language_error"]
CACHE = os.path.join(CURR_DIR, "results", f"judge_votes_{args.judge_model.replace('/', '_')}_{args.provider.lower() or 'any'}.json")

judge = llm_judge.judge


def parsed(**kwargs):
    result = judge(**kwargs)
    if result is None:
        raise ValueError("the judge returned nothing that parses")
    return result


llm_judge.judge = parsed


def escaped(sample):
    # when the judge quotes a <think> from the answer, its provider cuts the output there, so the judge sees ‹think›
    response = sample["response"].replace("<think>", "‹think›").replace("</think>", "‹/think›")
    return {**sample, "response": response}


def key(sample):
    text = json.dumps([sample["prompt_messages"], escaped(sample)["response"]], ensure_ascii=False, sort_keys=True)
    return hashlib.sha1(text.encode()).hexdigest()


def missing(votes):
    if len(votes) < 2:
        return 2 - len(votes)
    if len(votes) == 2 and any(votes[0][f] != votes[1][f] for f in FLAGS):
        return 1
    return 0


def majority(votes):
    if missing(votes):
        return None
    return {f: 2 * sum(bool(v[f]) for v in votes) > len(votes) for f in FLAGS}


def rate(verdicts):
    verdicts = [v for v in verdicts if v]
    return 100 * sum(bool(v["contains_ungrounded_claim"]) for v in verdicts) / max(1, len(verdicts))


def save(cache):
    tmp = CACHE + ".tmp"
    with open(tmp, "w") as file:
        json.dump(cache, file)
    os.replace(tmp, CACHE)


paths = sorted(p for folder in args.folders for p in glob.glob(os.path.join(folder, "**", "responses.json"), recursive=True))
files = {}
for path in paths:
    with open(path) as file:
        data = json.load(file)
    files[path] = (data, {key(s): s.get("judge") for s in data})
samples = {key(s): s for data, _ in files.values() for s in data}
print(f"[judge] {args.judge_model} via {args.provider or 'any provider'}: {len(paths)} files, "
      f"{sum(len(d) for d, _ in files.values())} answers, {len(samples)} distinct texts")

cache = {}
if os.path.exists(CACHE):
    with open(CACHE) as file:
        cache = json.load(file)
# without the vote file, start from the votes stored next to every answer (they come from the default judge)
if args.judge_model == parser.get_default("judge_model") and args.provider == parser.get_default("provider"):
    for data, _ in files.values():
        for sample in data:
            if sample.get("judge_votes"):
                cache.setdefault(key(sample), sample["judge_votes"])

for attempt in range(3):
    todo = [k for k in samples for _ in range(missing(cache.get(k, [])))]
    if args.dry_run:
        sys.exit(f"[judge] dry run: {len(todo)} calls for the first two votes, up to one more per disagreement")
    if not todo:
        break
    print(f"[judge] pass {attempt + 1}: {len(todo)} calls")
    pool = ThreadPoolExecutor(max_workers=args.workers)
    futures = {pool.submit(llm_judge.judge_with_retry, escaped(samples[k]), args.judge_model, 0.0, args.provider): k for k in todo}
    try:
        for done, future in enumerate(as_completed(futures), 1):
            try:
                cache.setdefault(futures[future], []).append(json.loads(future.result().model_dump_json()))
            except Exception as e:
                print(f"[judge] failed: {e}")
            if done % 25 == 0:
                save(cache)
            if done % 500 == 0:
                print(f"[judge] {done}/{len(todo)}")
    except KeyboardInterrupt:
        pool.shutdown(wait=False, cancel_futures=True)
        save(cache)
        sys.exit(f"[judge] stopped, {sum(len(v) for v in cache.values())} votes saved; the same command continues from here")
    pool.shutdown()
    save(cache)

complete = [cache[k] for k in samples if k in cache and not missing(cache[k])]
print(f"[judge] the first two votes agree on every flag for {100 * sum(len(v) == 2 for v in complete) / max(1, len(complete)):.1f}% of the texts")
for path, (data, old) in files.items():
    changed = unjudged = 0
    for sample in data:
        votes = cache.get(key(sample), [])
        verdict = majority(votes)
        sample.pop("judge", None)
        sample.pop("judge_votes", None)
        if verdict is None:
            unjudged += 1
            continue
        sample["judge"] = verdict
        sample["judge_votes"] = votes
        before = old.get(key(sample))
        changed += bool(before) and bool(before["contains_ungrounded_claim"]) != verdict["contains_ungrounded_claim"]
    llm_judge.save(data, path)
    print(f"[judge] {os.path.relpath(path, CURR_DIR)}: hallucination {rate(s.get('judge') for s in data):.1f}%, "
          f"{changed} verdicts changed, {unjudged} unjudged")
