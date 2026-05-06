"""Parquet → BenchItem loader for MemoryAgentBench.

Each row has:
  - context: str    (the haystack the system must "remember")
  - questions: ndarray[str]
  - answers: ndarray[ndarray[str]]    (per-question list of acceptable gold answers)
  - metadata: dict   (includes 'source' identifying which sub-task variant)

We yield one BenchItem per (row, question), so the runner can iterate
question-by-question while the adapter ingests `context` once per row.
"""

from __future__ import annotations

import fnmatch
from dataclasses import dataclass
from typing import Iterator

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download


SUBTASKS = (
    "Accurate_Retrieval",
    "Conflict_Resolution",
    "Long_Range_Understanding",
    "Test_Time_Learning",
)


@dataclass
class RowItem:
    """One whole row: context + many questions."""
    subtask: str
    source: str
    row_idx: int
    context: str
    questions: list[str]
    gold_answers: list[list[str]]


def load_subtask(subtask: str, *, source_filter: str | None = None) -> Iterator[RowItem]:
    """Yield rows from one MemoryAgentBench subtask. `source_filter` is a
    glob (e.g. 'factconsolidation_*_6k') matched against `metadata.source`."""
    if subtask not in SUBTASKS:
        raise ValueError(f"unknown subtask: {subtask!r}; must be one of {SUBTASKS}")
    path = hf_hub_download(
        "ai-hyz/MemoryAgentBench",
        f"data/{subtask}-00000-of-00001.parquet",
        repo_type="dataset",
    )
    df = pq.read_table(path).to_pandas()
    for i, row in df.iterrows():
        md = row["metadata"]
        source = (md.get("source", "") if hasattr(md, "get") else "") or ""
        if source_filter and not fnmatch.fnmatch(source, source_filter):
            continue
        # Coerce the numpy arrays to plain Python lists so downstream code is simple.
        questions = [str(q) for q in row["questions"]]
        gold = [[str(a) for a in answers] for answers in row["answers"]]
        yield RowItem(
            subtask=subtask,
            source=source,
            row_idx=int(i),
            context=str(row["context"]),
            questions=questions,
            gold_answers=gold,
        )
