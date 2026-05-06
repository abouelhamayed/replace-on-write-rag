"""BM25 RAG adapter.

Chunk the context, BM25-rank chunks for the question, dump top-k into
the LLM prompt, take the answer.

Implementation choices:
  - Okapi BM25 (no IDF smoothing tweak), k1=1.5, b=0.75.
  - chunk_chars=4096 with 256-char overlap (≈ 1K tokens per chunk).
  - top_k=5 by default — same as the paper's reported RAG setup.

Tokenization: lower-cased alphanumeric runs. Good enough; the paper
also doesn't specify exact tokenization for its BM25 baseline.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from ..chunking import chunk_text
from ..llm import LLM


_TOK = re.compile(r"[A-Za-z0-9_]+")


def _toks(s: str) -> list[str]:
    return [t.lower() for t in _TOK.findall(s)]


_SYS = "You answer the user's question using only the retrieved passages. If the passages do not contain the answer, say 'I don't know'. Be brief and direct."

_USER = """Question: {q}

Retrieved passages (most relevant first):
{passages}

Answer briefly with just the answer. No explanation unless asked."""


class BM25RAG:
    name = "bm25_rag"

    def __init__(self, llm: LLM, *, top_k: int = 5, chunk_chars: int = 4096, overlap_chars: int = 256, k1: float = 1.5, b: float = 0.75, max_answer_tokens: int = 128) -> None:
        self.llm = llm
        self.top_k = top_k
        self.chunk_chars = chunk_chars
        self.overlap_chars = overlap_chars
        self.k1 = k1
        self.b = b
        self.max_answer_tokens = max_answer_tokens
        self._chunk_texts: list[str] = []
        self._chunk_toks: list[list[str]] = []
        self._df: Counter[str] = Counter()
        self._avgdl: float = 0.0

    def ingest(self, context: str) -> None:
        chunks = chunk_text(context, chunk_chars=self.chunk_chars, overlap_chars=self.overlap_chars)
        self._chunk_texts = [c.text for c in chunks]
        self._chunk_toks = [_toks(c.text) for c in chunks]
        self._df = Counter()
        for toks in self._chunk_toks:
            for t in set(toks):
                self._df[t] += 1
        n = len(self._chunk_toks)
        self._avgdl = (sum(len(t) for t in self._chunk_toks) / n) if n else 0.0

    def _bm25_score(self, q_toks: list[str], doc: list[str]) -> float:
        if not q_toks or not doc:
            return 0.0
        N = len(self._chunk_toks)
        score = 0.0
        for term in q_toks:
            df = self._df.get(term, 0)
            if df == 0:
                continue
            idf = math.log(1 + (N - df + 0.5) / (df + 0.5))
            tf = doc.count(term)
            if tf == 0:
                continue
            norm = 1 - self.b + self.b * (len(doc) / (self._avgdl or 1.0))
            score += idf * ((tf * (self.k1 + 1)) / (tf + self.k1 * norm))
        return score

    def answer(self, question: str) -> str:
        if not self._chunk_texts:
            return "I don't know"
        q_toks = _toks(question)
        scored = [(self._bm25_score(q_toks, d), i) for i, d in enumerate(self._chunk_toks)]
        scored.sort(key=lambda x: x[0], reverse=True)
        top = [self._chunk_texts[i] for s, i in scored[: self.top_k] if s > 0]
        if not top:
            return "I don't know"
        passages = "\n\n---\n\n".join(top)
        return self.llm.chat(_SYS, _USER.format(q=question, passages=passages), max_tokens=self.max_answer_tokens).strip()
