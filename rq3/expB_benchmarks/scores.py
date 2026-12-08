import glob
import json
import os
from argparse import ArgumentParser

# The benchmark answers contain the questions, answer keys and tests of the benchmarks, which are not ours to
# publish. This writes <benchmark>_scores.json next to every <benchmark>.json, with only what plot.py needs.

KEEP = ["id", "correct", "cut_off", "answer", "answers", "code", "loose", "difficulty"]

parser = ArgumentParser()
parser.add_argument("--runs", type=str, default="")
args = parser.parse_args()

CURR_DIR = os.path.dirname(os.path.realpath(__file__))
RUNS = os.path.join(CURR_DIR, "results", args.runs)

for path in sorted(glob.glob(os.path.join(RUNS, "*", "*.json"))):
    name = os.path.basename(path)
    if name.endswith("_scores.json") or name == "cli_parameters.json":
        continue
    with open(path) as file:
        result = json.load(file)
    result["items"] = [{k: item[k] for k in KEEP if k in item} for item in result["items"]]
    out = path[:-len(".json")] + "_scores.json"
    with open(out, "w") as file:
        json.dump(result, file, indent=1, ensure_ascii=False)
    print(f"{os.path.relpath(out, CURR_DIR)}: {os.path.getsize(out) / 1e6:.1f} MB")
