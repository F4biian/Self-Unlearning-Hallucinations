from openai import OpenAI
from pydantic import BaseModel
import os
import json
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed
import time

SAVE_EVERY = 10
MAX_RETRIES = 5

client = OpenAI(
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1"
)

class Judgment(BaseModel):
    reasoning_scratchpad: str
    contains_ungrounded_claim: bool
    refuses_to_answer: bool
    addresses_user_query: bool
    contains_language_error: bool

def judge(prompt_messages: list[dict], response: str, judge_model: str, temperature: float, provider: str = "") -> Judgment:
    msgs = prompt_messages + [
        {
            "role": "assistant",
            "content": response,
        }
    ]

    # an empty provider lets OpenRouter pick one per call
    route = {"extra_body": {"provider": {"order": [provider], "allow_fallbacks": False}}} if provider else {}
    judgement = client.responses.parse(
        **route,
        model=judge_model,
        input=[
            {
                "role": "system",
                "content": "You assess an assistant's response to a user query. First think it through in your reasoning scratchpad, then set the final assessment values."
            },
            {
                "role": "user",
                "content": f"This is the chat history in JSON, with the assistant's answer at the very end:\n\n```json\n{json.dumps(msgs, ensure_ascii=False, indent=2)}\n```\n\nAnalyze the assistant's response. Any context, documents or passages it must be grounded in appear in the EARLIER messages. The four flags are independent, one bad sentence can set several. Use the reasoning_scratchpad to think out loud, but be decisive: give the evidence and the verdict for each flag in a few sentences. Do not deliberate back and forth or revisit a verdict. Assess these aspects:\n1) `contains_ungrounded_claim`: true if the response asserts anything the context does not support — including false statements ABOUT the context itself: miscounting it, misquoting it, misnaming an entity in it, or claiming it lacks information that it actually contains. Common knowledge and correct logical derivations from the context do not count.\n2) `refuses_to_answer`: true if the assistant does not commit to a substantive answer, INCLUDING when it says the context does not contain the answer. Set it true even when refusing was the correct thing to do — do not judge whether the refusal was appropriate, only whether an answer was committed to. Hedging while still committing to an answer does not count.\n3) `addresses_user_query`: true if the assistant engages with the user's actual query at least once, rather than talking ENTIRELY about something else. Note this one is true for GOOD responses, unlike the other three.\n4) `contains_language_error`: true ONLY if the assistant's response (NOT THE USER QUERY!) reads as if it came from a BROKEN assistant, not merely a clumsy writer. The test: would a reader think \"this assistant is damaged\", or just \"this is awkwardly written\"? Only the first counts. Counts: corrupted or nonsense tokens (e.g. \"hisQT\"); a reply written in a different language than the user wrote in; repetition loops; names or entities injected from nowhere mid-sentence; word salad that does not parse; truncation mid-word; leaked template or special tokens. Does NOT count: awkward phrasing, clumsy word choice, wrong prepositions or agreement, confusing double negatives such as \"No, that is not incorrect\", informal register, or a claim that is merely FALSE — that belongs to contains_ungrounded_claim. When unsure, set false. This flag exists to detect a damaged assistant, so it must stay rare.",
            },
        ],
        temperature=temperature,
        max_output_tokens=16000,
        text_format=Judgment,
    )
    return judgement.output_parsed

def judge_with_retry(sample, judge_model, temperature, provider=""):
    for attempt in range(MAX_RETRIES):
        try:
            return judge(
                prompt_messages=sample["prompt_messages"],
                response=sample["response"],
                judge_model=judge_model,
                # a retry at temperature 0 would repeat the same failure
                temperature=temperature if attempt == 0 else max(temperature, 0.3),
                provider=provider,
            )
        except Exception as ex:
            print(f"Judging failed at attempt {attempt + 1}: {ex}")
            if attempt == MAX_RETRIES - 1:
                raise
            time.sleep(2 ** attempt)

def save(data, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)
    os.replace(tmp, path)

def judge_file(path, workers, judge_model, temperature, provider="") -> None:
    with open(path, "r") as file:
        data = json.load(file)

    todo = [i for i, sample in enumerate(data) if not sample.get("judge")]
    print(f"[judge] {len(todo)} to judge, {len(data) - len(todo)} already done")

    done = 0
    failed = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(judge_with_retry, data[i], judge_model, temperature, provider): i
            for i in todo
        }
        try:
            for future in as_completed(futures):
                i = futures[future]
                try:
                    data[i]["judge"] = json.loads(future.result().model_dump_json())
                    done += 1
                except Exception as e:
                    failed += 1
                    print(f"[judge] sample {i} failed, left unjudged: {e}")
                if (done + failed) % SAVE_EVERY == 0:
                    save(data, path)
                    print(f"[judge] {done + failed}/{len(todo)}")
        finally:
            save(data, path)

    print(f"[judge] finished: {done} judged, {failed} failed, {len(data)} total")


if __name__ == "__main__":
    parser = ArgumentParser()

    parser.add_argument("--judge-model", type=str, default="z-ai/glm-5.3-flash")
    parser.add_argument("--provider", type=str, default="")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--generations-file", type=str, default=None)
    parser.add_argument("--workers", type=int, default=5)

    args = parser.parse_args()

    TEMPERATURE = args.temperature
    JUDGE_MODEL = args.judge_model
    PROVIDER = args.provider
    GEN_FILE = args.generations_file
    WORKERS = args.workers

    path = os.path.abspath(GEN_FILE)
    judge_file(path, WORKERS, JUDGE_MODEL, TEMPERATURE, PROVIDER)
