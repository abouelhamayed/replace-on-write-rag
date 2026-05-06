"""Accuracy + per-source breakdown."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass


@dataclass
class ItemResult:
    subtask: str
    source: str
    row_idx: int
    q_idx: int
    question: str
    gold: list[str]
    prediction: str
    score: int
    ingest_seconds: float
    answer_seconds: float


def summarize(results: list[ItemResult]) -> dict:
    if not results:
        return {"n": 0, "accuracy": 0.0}
    overall_n = len(results)
    overall_correct = sum(r.score for r in results)
    by_source: dict[str, list[int]] = defaultdict(list)
    by_subtask: dict[str, list[int]] = defaultdict(list)
    for r in results:
        by_source[r.source].append(r.score)
        by_subtask[r.subtask].append(r.score)
    return {
        "n": overall_n,
        "correct": overall_correct,
        "accuracy": overall_correct / overall_n,
        "mean_ingest_s_per_row": _mean_ingest(results),
        "mean_answer_s": sum(r.answer_seconds for r in results) / overall_n,
        "by_source": {
            s: {"n": len(v), "correct": sum(v), "accuracy": sum(v) / len(v)}
            for s, v in by_source.items()
        },
        "by_subtask": {
            s: {"n": len(v), "correct": sum(v), "accuracy": sum(v) / len(v)}
            for s, v in by_subtask.items()
        },
    }


def _mean_ingest(results: list[ItemResult]) -> float:
    """Ingest is per-row; average over distinct (subtask, row_idx)."""
    seen: dict[tuple[str, int], float] = {}
    for r in results:
        seen.setdefault((r.subtask, r.row_idx), r.ingest_seconds)
    if not seen:
        return 0.0
    return sum(seen.values()) / len(seen)
