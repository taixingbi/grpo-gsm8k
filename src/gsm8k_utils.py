"""GSM8K prompt construction, answer extraction, and reward functions."""
from __future__ import annotations

import re

SYSTEM_PROMPT = (
    "You are a careful math tutor. Solve the problem step by step. "
    "At the end, write the final numeric answer on its own line in the form "
    "'#### <number>' with no units."
)

_NUM = r"-?\$?\d[\d,]*(?:\.\d+)?"


def normalize_number(s: str | None) -> str | None:
    if s is None:
        return None
    s = s.strip().replace(",", "").replace("$", "").rstrip(".")
    if not s:
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    if v == int(v):
        return str(int(v))
    return f"{v:.6g}"


def extract_gold(answer: str) -> str | None:
    """GSM8K gold answers end with '#### <number>'."""
    m = re.search(r"####\s*(" + _NUM + ")", answer)
    return normalize_number(m.group(1)) if m else None


def extract_pred(text: str) -> tuple[str | None, bool]:
    """Return (normalized answer, followed_format).

    Preference: last '#### N', then last \\boxed{N}, then last number in text.
    followed_format is True only for the '#### N' form.
    """
    m = re.findall(r"####\s*(" + _NUM + ")", text)
    if m:
        return normalize_number(m[-1]), True
    m = re.findall(r"\\boxed\{\s*(" + _NUM + r")\s*\}", text)
    if m:
        return normalize_number(m[-1]), False
    m = re.findall(_NUM, text)
    if m:
        return normalize_number(m[-1]), False
    return None, False


def build_prompt(question: str) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]


def to_grpo_example(ex: dict) -> dict:
    return {"prompt": build_prompt(ex["question"]), "gold": extract_gold(ex["answer"])}


def _text(completion) -> str:
    # TRL passes conversational completions as [{"role": "assistant", "content": ...}]
    if isinstance(completion, list):
        return completion[0]["content"] if completion else ""
    return completion


def correctness_reward(completions, gold, **kwargs) -> list[float]:
    out = []
    for c, g in zip(completions, gold):
        pred, _ = extract_pred(_text(c))
        out.append(1.0 if pred is not None and pred == g else 0.0)
    return out


def format_reward(completions, **kwargs) -> list[float]:
    """Small shaping bonus for ending with a '#### N' line."""
    out = []
    for c in completions:
        t = _text(c).strip()
        last = t.splitlines()[-1] if t else ""
        out.append(0.2 if re.fullmatch(r"\s*####\s*" + _NUM + r"\s*", last) else 0.0)
    return out
