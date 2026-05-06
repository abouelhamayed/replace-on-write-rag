"""Run an adapter on a stream of RowItems and score each question.

Pattern: ingest the row's context once, then answer each question and
score it against the row's gold list via the LLM judge.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

from .adapters import Adapter
from .judge import judge
from .llm import LLM
from .loaders import RowItem
from .metrics import ItemResult


def run_adapter_on_rows(
    *,
    adapter: Adapter,
    rows: Iterable[RowItem],
    judge_llm: LLM,
    out_path: Path | None = None,
    max_questions_per_row: int | None = None,
    verbose: bool = True,
) -> list[ItemResult]:
    results: list[ItemResult] = []
    for row in rows:
        try:
            t0 = time.time()
            adapter.ingest(row.context)
            ingest_s = time.time() - t0
        except Exception as e:  # noqa: BLE001
            if verbose:
                print(
                    f"  [INGEST-ERR] {adapter.name} {row.subtask}/{row.source} row={row.row_idx} -> {type(e).__name__}: {e}",
                    flush=True,
                )
            continue

        n_q = len(row.questions)
        if max_questions_per_row is not None:
            n_q = min(n_q, max_questions_per_row)
        if verbose:
            print(
                f"  [{adapter.name}] {row.subtask}/{row.source} row={row.row_idx} ingest={ingest_s:.1f}s ({n_q} questions)",
                flush=True,
            )
        for q_idx in range(n_q):
            question = row.questions[q_idx]
            golds = row.gold_answers[q_idx]
            try:
                t1 = time.time()
                pred = adapter.answer(question)
                ans_s = time.time() - t1
            except Exception as e:  # noqa: BLE001
                if verbose:
                    print(
                        f"     [ANS-ERR] q={q_idx} -> {type(e).__name__}: {e}",
                        flush=True,
                    )
                pred = f"<error: {type(e).__name__}>"
                ans_s = 0.0
            score = judge(judge_llm, question=question, golds=golds, prediction=pred)
            r = ItemResult(
                subtask=row.subtask,
                source=row.source,
                row_idx=row.row_idx,
                q_idx=q_idx,
                question=question,
                gold=golds,
                prediction=pred,
                score=score,
                ingest_seconds=ingest_s if q_idx == 0 else 0.0,
                answer_seconds=ans_s,
            )
            results.append(r)
            if out_path is not None:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                with out_path.open("a") as f:
                    f.write(json.dumps(asdict(r)) + "\n")
            if verbose and q_idx % 10 == 0:
                acc_so_far = sum(x.score for x in results) / len(results)
                print(
                    f"     q{q_idx:3} ans={ans_s:.1f}s score={score} | running_acc={acc_so_far:.3f}",
                    flush=True,
                )
    return results
