"""Sliding-window character chunker.

The MemoryAgentBench paper uses ~1024-token chunks for its RAG baselines.
We use a character-based approximation (~4 chars/token) — same effect,
no tokenizer dependency in the chunker.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Chunk:
    text: str
    start: int  # character offset in the source context
    end: int


def chunk_text(text: str, chunk_chars: int = 4096, overlap_chars: int = 256) -> list[Chunk]:
    """Yield chunks of `chunk_chars` characters with `overlap_chars` overlap."""
    out: list[Chunk] = []
    if chunk_chars <= 0:
        raise ValueError("chunk_chars must be > 0")
    if overlap_chars < 0 or overlap_chars >= chunk_chars:
        raise ValueError("overlap_chars must be in [0, chunk_chars)")
    step = chunk_chars - overlap_chars
    n = len(text)
    i = 0
    while i < n:
        end = min(i + chunk_chars, n)
        out.append(Chunk(text=text[i:end], start=i, end=end))
        if end == n:
            break
        i += step
    return out
