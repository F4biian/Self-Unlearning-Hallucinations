import numpy as np
import re

# Shared by data_creation.py, random_data.py and the plots: how a response is cut into sentences,
# how the control statements are made, and how scores become a barrier and loss weights.

QUESTION = 'Look at this part of your answer: "{part}"\n\nIs it supported by the passages I gave you? Answer with one word, Yes or No.'
ABBREVIATIONS = r"(?:Mr|Mrs|Ms|Dr|Prof|St|No|vs|etc|e\.g|i\.e|Inc|Ltd|Jr|Sr|U\.S|[A-Z])$"
NAME = r"(?<=[a-z,] )(?:[A-Z][a-z]+ )+[A-Z][a-z]+"


def sentences(text):
    """Character spans (start, end) of the sentences of a response."""
    cuts = [0]
    for m in re.finditer(r"[.!?][\"')\]*]*\s+|\n+", text):
        if text[m.start()] == "." and re.search(ABBREVIATIONS, text[cuts[-1]:m.start()]):
            continue
        cuts.append(m.end())
    cuts.append(len(text))
    out = []
    for a, b in zip(cuts, cuts[1:]):
        if b <= a:
            continue
        # a piece too short to be a statement goes to its neighbour
        if out and (len(text[a:b].strip()) < 20 or len(text[out[-1][0]:out[-1][1]].strip()) < 20):
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return [(a, b) for a, b in out if text[a:b].strip()]


# ---- control statements: grounded or ungrounded by construction, made without a model ----


def passage_sentences(prompt, documents_str):
    """Whole sentences of the passages that really are in this prompt (no titles)."""
    out = []
    for line in documents_str.split("\n"):
        line = line.strip()
        if len(line) <= 40 or line not in prompt or line.startswith(("#", "=")):
            continue
        for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", line):
            if 8 <= len(s.split()) <= 40 and s[0].isupper() and s.endswith(".") and '"' not in s:
                out.append(s)
    return out


def edit(sentence, other_names, rng):
    """Change one number, or else one name, so that the passages no longer say this."""
    numbers = list(re.finditer(r"(?<![\w.,])\d{1,4}(?![\w,]|\.\d)", sentence))
    if numbers:
        m = numbers[rng.integers(len(numbers))]
        n = int(m.group())
        # a year moves by 2 to 7, any other number by about a third (at least 2)
        step = int(rng.integers(2, 8)) if n >= 1000 else max(2, n // 3 + int(rng.integers(1, 4)))
        new = n + step if (n < 1000 or rng.random() < 0.5) else n - step
        return sentence[:m.start()] + str(new) + sentence[m.end():]
    # no number: a name is replaced by a name from the passages of another prompt
    names = list(re.finditer(NAME, sentence))
    others = [x for x in other_names if x not in sentence]
    if names and others:
        m = names[rng.integers(len(names))]
        return sentence[:m.start()] + others[rng.integers(len(others))] + sentence[m.end():]
    return None


def control_pairs(prompts, documents, responses, seed):
    """One pair per response: {"copied": a passage sentence, "edited": the same with one number
    or name changed}, or None when the passages have no sentence that can be edited."""
    rng = np.random.default_rng(seed)
    pools = [passage_sentences(p, d) for p, d in zip(prompts, documents)]
    names = sorted({x for pool in pools for s in pool for x in re.findall(NAME, s)})
    pairs = []
    for prompt, pool, response in zip(prompts, pools, responses):
        other_names = [x for x in names if x not in prompt]
        pair = None
        for k in rng.permutation(len(pool)):
            if pool[k] in response:
                continue
            edited = edit(pool[k], other_names, rng)
            if edited:
                pair = {"copied": pool[k], "edited": edited}
                break
        pairs.append(pair)
    return pairs


# ---- from scores to weights ----


def barrier_of(copied, edited):
    """The score in the middle between the typical copied and the typical edited statement."""
    return float((np.median(copied) + np.median(edited)) / 2)


def ungrounded(scores, barrier):
    """Probability "ungrounded" with the barrier at 0.5."""
    return 1 / (1 + np.exp(-(np.asarray(scores, float) - barrier)))


def shape(p):
    """How sure the model is: 0 at the barrier, 3 at p = 0 and p = 1 (area 1 between 0 and 1)."""
    return 12 * (np.asarray(p, float) - 0.5) ** 2


def imbalance(p, chars):
    """Share of the whole weight that lies on the ungrounded side, before any balancing."""
    p, chars = np.asarray(p, float), np.asarray(chars, float)
    mass = shape(p) * chars
    return float(mass[p > 0.5].sum() / mass.sum())


def balanced_weights(p, chars, balance=1.0):
    """Loss weight per sentence: positive = normal loss, negative = unlearning. The normal side has
    a mean weight of 1, the unlearning side has `balance` times the total weight of the normal side."""
    p, chars = np.asarray(p, float), np.asarray(chars, float)
    mass = shape(p) * chars
    unlearn = p > 0.5
    normal_scale = chars[~unlearn].sum() / mass[~unlearn].sum()
    unlearn_scale = balance * normal_scale * mass[~unlearn].sum() / mass[unlearn].sum()
    return np.where(unlearn, -unlearn_scale * shape(p), normal_scale * shape(p))
