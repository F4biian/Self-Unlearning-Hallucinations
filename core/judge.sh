#!/usr/bin/env bash
# Judges every responses.json below a folder with llm_judge.py. Answers that are already judged are skipped.
[ -z "${BASH_VERSION:-}" ] && exec bash "$0" "$@"
set -o pipefail
ORIG_PWD=$PWD
cd "$(dirname "${BASH_SOURCE[0]}")"

# the folder is resolved against the calling folder first, then against core/
ROOT_ARG=${1:-ft_results}
case $ROOT_ARG in
  /*) ROOT=$(cd "$ROOT_ARG" 2>/dev/null && pwd) ;;
  *)  ROOT=$(cd "$ORIG_PWD/$ROOT_ARG" 2>/dev/null && pwd) \
        || ROOT=$(cd "$ROOT_ARG" 2>/dev/null && pwd) ;;
esac
[[ -n $ROOT ]] || { echo "no such dir: $ROOT_ARG"; exit 1; }

SCRIPT=${SCRIPT:-llm_judge.py}
PYTHON=${PYTHON:-python}
JUDGE_MODEL=${JUDGE_MODEL:-z-ai/glm-5.3-flash}
PROVIDER=${PROVIDER:-}
TEMPERATURE=${TEMPERATURE:-0.0}
WORKERS=${WORKERS:-20}
FILES_AT_ONCE=${FILES_AT_ONCE:-1}
DRY_RUN=${DRY_RUN:-0}

[[ -f $SCRIPT ]] || { echo "[judge] judge script not found: $SCRIPT (set SCRIPT=...)"; exit 1; }

SCAN=$($PYTHON - "$ROOT" <<'PY'
import json, os, sys
for dirpath, _, names in sorted(os.walk(sys.argv[1])):
    if "responses.json" not in names:
        continue
    path = os.path.join(dirpath, "responses.json")
    try:
        with open(path) as fh:
            data = json.load(fh)
    except Exception as exc:
        print(f"BAD\t{path}\t0\t0\t{type(exc).__name__}: {exc}")
        continue
    todo = sum(1 for s in data if not s.get("judge"))
    print(f"{'TODO' if todo else 'DONE'}\t{path}\t{todo}\t{len(data)}")
PY
) || { echo "[judge] scan failed"; exit 1; }

FILES=(); DONE=(); BAD=()
while IFS=$'\t' read -r kind path todo total rest; do
  [[ -z $kind ]] && continue
  case $kind in
    TODO) FILES+=("$path"); echo "  todo  ${path#"$ROOT"/}  ($todo/$total unjudged)" ;;
    DONE) DONE+=("$path") ;;
    BAD)  BAD+=("$path");  echo "  BAD   ${path#"$ROOT"/}  ($rest)" ;;
  esac
done <<< "$SCAN"

echo "[judge] $ROOT: ${#FILES[@]} file(s) to judge, ${#DONE[@]} already complete, ${#BAD[@]} unreadable"
(( ${#FILES[@]} )) || { echo "[judge] nothing to do"; exit $(( ${#BAD[@]} > 0 )); }
echo "[judge] model=$JUDGE_MODEL provider=${PROVIDER:-any} temp=$TEMPERATURE workers=$WORKERS files_at_once=$FILES_AT_ONCE"

if (( DRY_RUN )); then echo "[judge] DRY_RUN=1, nothing executed"; exit 0; fi
[[ -n ${OPENROUTER_API_KEY:-} ]] || { echo "[judge] OPENROUTER_API_KEY is not set"; exit 1; }

FAILED=()
judge_one() {
  local f=$1
  echo "[judge] ${f#"$ROOT"/}"
  $PYTHON "$SCRIPT" \
    --judge-model "$JUDGE_MODEL" \
    --provider "$PROVIDER" \
    --temperature "$TEMPERATURE" \
    --workers "$WORKERS" \
    --generations-file "$f" \
    || { echo "[judge] FAILED ${f#"$ROOT"/}"; return 1; }
}

if (( FILES_AT_ONCE <= 1 )); then
  for f in "${FILES[@]}"; do judge_one "$f" || FAILED+=("$f"); done
else
  MARK=$(mktemp); : > "$MARK"
  sem() { while (( $(jobs -rp | wc -l) >= FILES_AT_ONCE )); do sleep 2; done; }
  for f in "${FILES[@]}"; do
    sem
    { judge_one "$f" || echo "$f" >> "$MARK"; } &
  done
  wait
  while IFS= read -r line; do [[ -n $line ]] && FAILED+=("$line"); done < "$MARK"
  rm -f "$MARK"
fi

# a run exits 0 even when single answers stay unjudged, so count what is left
echo
echo "===================== summary ====================="
$PYTHON - "$ROOT" <<'PY'
import json, os, sys
left = 0
for dirpath, _, names in sorted(os.walk(sys.argv[1])):
    if "responses.json" not in names:
        continue
    path = os.path.join(dirpath, "responses.json")
    try:
        with open(path) as fh:
            data = json.load(fh)
    except Exception:
        print(f"  {os.path.relpath(path, sys.argv[1]):60s} UNREADABLE")
        continue
    todo = sum(1 for s in data if not s.get("judge"))
    left += todo
    flag = "" if not todo else f"   <-- {todo} still unjudged"
    print(f"  {os.path.relpath(path, sys.argv[1]):60s} {len(data) - todo}/{len(data)} judged{flag}")
print(f"\n  total still unjudged: {left}")
PY
echo "==================================================="
echo "[judge] done: ${#FAILED[@]} failed of ${#FILES[@]}"
(( ${#FAILED[@]} )) && printf '  %s\n' "${FAILED[@]}"
exit $(( ${#FAILED[@]} > 0 || ${#BAD[@]} > 0 ))
