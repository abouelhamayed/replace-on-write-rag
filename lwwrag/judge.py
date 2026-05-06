"""LLM-as-judge for MemoryAgentBench.

The paper uses a GPT-4 judge against a list of acceptable gold answers.
We use the same chat LLM as our systems (for full local reproducibility).
The judge gets the question, the list of acceptable golds, and the model's
prediction, and emits 1/0.
"""

from __future__ import annotations

import re

from .llm import LLM


_SYS = """You grade a model's answer against a list of acceptable correct answers.

Output exactly one character: 1 if the prediction is correct or
semantically equivalent to ANY of the acceptable answers, 0 otherwise.

Rules:
- Substring match in the prediction is sufficient if it captures the
  acceptable answer's core meaning.
- "I don't know" / "no information" responses are 0 unless the
  acceptable answers are also refusals.
- Be strict on factual specifics (names, dates, numbers, places).
- Ignore extra commentary / padding from the model.

Output 1 or 0 — nothing else."""


_USER_TEMPLATE = """Question: {question}

Acceptable answers (correct if any one matches):
{golds_block}

Model prediction: {pred}

Output 1 or 0."""


def judge(llm: LLM, *, question: str, golds: list[str], prediction: str) -> int:
    block = "\n".join(f"- {g}" for g in golds) if golds else "(no acceptable answer)"
    user = _USER_TEMPLATE.format(question=question, golds_block=block, pred=prediction)
    out = llm.chat(_SYS, user, max_tokens=4).strip()
    m = re.search(r"[01]", out)
    if not m:
        return 0
    return int(m.group(0))
