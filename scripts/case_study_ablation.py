"""Reproduce the §4 case-study controlled ablation from the blog.

Question: "What is the place of death of the partner of the head of
government of the Council of People's Commissars?"
Gold answer: "Mansourah, Algeria"

We construct seven prompts from three sets of facts:
  G  = {351, 424, 394}            -- gold chain
  P  = {324, 422, 302}            -- prior-aligned chain
  D_n = a random sample of n facts whose text contains none of
        {Lenin, Krupskaya, Moscow, Tony Blair, Lerner, Mansourah,
         Algeria, "Council of People"}.

| # | Prompt                     | Expected |
|---|----------------------------|----------|
| E1  | G only (3 facts)         | ✓ Mansourah, Algeria |
| E2  | P only (3 facts)         | Moscow                |
| E3  | G ∪ P, sorted by id      | Moscow                |
| E3' | G ∪ P, prior-then-gold   | Moscow                |
| E3''| G ∪ P, gold-then-prior   | Moscow                |
| E4  | G ∪ D_100 (103 facts)    | ✓ Mansourah, Algeria |
| E5  | G ∪ P ∪ D_100 (106 facts)| Moscow                |

E3/E3'/E3'' are the decisive cells: with no other content in the
prompt at all, six facts in any of three orderings produce the
prior-chain answer. The operative variable is chain coexistence,
not noise.

Requires the OpenAI-compatible shim running (see README.md §1).
Runs on CPU side; ~7 LLM calls total.
"""

from __future__ import annotations

import json
import random
import re

from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq

from lwwrag.llm import LLM


QUESTION = (
    "What is the place of death of the partner of the head of government "
    "of the Council of People's Commissars?"
)
GOLD = "Mansourah, Algeria"
PRIOR_ANSWER = "Moscow"

GOLD_CHAIN_IDS = [351, 424, 394]
PRIOR_CHAIN_IDS = [324, 422, 302]


def _load_haystack() -> str:
    """Pull the `factconsolidation_mh_6k` haystack from MemoryAgentBench."""
    path = hf_hub_download(
        "ai-hyz/MemoryAgentBench",
        "data/Conflict_Resolution-00000-of-00001.parquet",
        repo_type="dataset",
    )
    df = pq.read_table(path).to_pandas()
    return next(
        row["context"]
        for _, row in df.iterrows()
        if row["metadata"]["source"] == "factconsolidation_mh_6k"
    )


def _parse_facts(text: str) -> list[tuple[int, str]]:
    facts = []
    for ln in text.split("\n"):
        m = re.match(r"^\s*(\d+)\.\s*(.*)$", ln.strip())
        if m:
            facts.append((int(m.group(1)), m.group(2)))
    return facts


def _classify(pred: str) -> str:
    if GOLD.lower() in pred.lower():
        return "gold"
    if PRIOR_ANSWER.lower() in pred.lower():
        return "prior"
    return "other"


def main() -> int:
    haystack = _load_haystack()
    all_facts = _parse_facts(haystack)
    fact_by_id = {fid: text for fid, text in all_facts}

    G = [(fid, fact_by_id[fid]) for fid in GOLD_CHAIN_IDS]
    P = [(fid, fact_by_id[fid]) for fid in PRIOR_CHAIN_IDS]

    chain_ids = set(GOLD_CHAIN_IDS) | set(PRIOR_CHAIN_IDS)
    prior_keywords = [
        "lenin", "krupskaya", "moscow", "tony blair", "lerner",
        "mansourah", "algeria", "council of people",
    ]
    clean_distractors = [
        (fid, text)
        for fid, text in all_facts
        if fid not in chain_ids
        and not any(kw in text.lower() for kw in prior_keywords)
    ]
    print(f"  total facts in haystack: {len(all_facts)}")
    print(f"  clean distractors available: {len(clean_distractors)}")

    random.seed(7)
    D_100 = random.sample(clean_distractors, 100)

    def fmt(facts: list[tuple[int, str]]) -> str:
        return "\n".join(f"{fid}. {text}" for fid, text in facts)

    cells = [
        ("E1   G only",
         G),
        ("E2   P only",
         P),
        ("E3   G ∪ P sorted by id",
         sorted(G + P, key=lambda f: f[0])),
        ("E3'  G ∪ P prior-then-gold",
         P + G),
        ("E3'' G ∪ P gold-then-prior",
         G + P),
        ("E4   G ∪ D_100",
         sorted(G + D_100, key=lambda f: f[0])),
        ("E5   G ∪ P ∪ D_100",
         sorted(G + P + D_100, key=lambda f: f[0])),
    ]

    llm = LLM()
    sys_prompt = "Answer using only the facts. Trace the chain. Be brief."
    results = []
    print()
    print("=" * 64)
    print(f"  Question: {QUESTION}")
    print(f"  Gold answer: {GOLD}")
    print("=" * 64)
    for label, facts in cells:
        user = (
            f"Facts:\n{fmt(facts)}\n\n"
            f"Question: {QUESTION}\n\nAnswer briefly."
        )
        pred = llm.chat(sys_prompt, user, max_tokens=128, temperature=0).strip()
        cls = _classify(pred)
        flag = {"gold": "✓ gold", "prior": "✗ prior", "other": "✗ other"}[cls]
        snippet = pred.replace("\n", " ")[:120]
        print(f"  {flag:8s}  [{label}]  {snippet!r}")
        results.append({"cell": label, "n_facts": len(facts), "pred": pred, "class": cls})

    out_path = "case_study_ablation_results.json"
    with open(out_path, "w") as f:
        json.dump({"question": QUESTION, "gold": GOLD, "cells": results}, f, indent=2)
    print(f"\n→ wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
