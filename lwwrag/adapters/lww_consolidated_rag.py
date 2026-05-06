"""Last-write-wins consolidated BM25-RAG.

At ingest, parses each numbered fact line, identifies the (predicate,
subject) it describes, and within each (predicate, subject) group keeps
only the highest-numbered fact. All other facts pass through unchanged.

This models the simplest replace-on-write memory architecture:
when a new observation supersedes an earlier one about the same
(subject, predicate), the earlier observation is dropped at ingest
time so it never reaches the answerer.

Compared to ConflictResolvedRAG (which uses an LLM as a contradiction
judge), this is a purely structural / deterministic consolidator that
does not consult the model at write time.
"""

from __future__ import annotations

import re
from typing import Iterable

from .bm25_rag import BM25RAG


# Templates are expressed as (regex anchored at line start, predicate key).
# The first capture group is the *subject* used to key the (predicate, subject)
# group. The trailing "is .+" / ".+" portion captures the object, which we
# discard for keying — only the subject and predicate matter for supersession.
_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"^The capital of (.+?) is .+\.?$"), "capital_of"),
    (re.compile(r"^The official language of (.+?) is .+\.?$"), "language_of"),
    (re.compile(r"^(.+?) is a citizen of .+\.?$"), "citizen_of"),
    (re.compile(r"^(.+?) is located in the continent of .+\.?$"), "continent_of"),
    (re.compile(r"^(.+?) is married to .+\.?$"), "married_to"),
    (re.compile(r"^(.+?) died in the city of .+\.?$"), "died_in_city"),
    (re.compile(r"^(.+?) was founded by .+\.?$"), "founded_by"),
    (re.compile(r"^(.+?) was founded in the city of .+\.?$"), "founded_in_city"),
    (re.compile(r"^(.+?) is associated with the sport of .+\.?$"), "sport"),
    (re.compile(r"^(.+?) was performed by .+\.?$"), "performed_by"),
    (re.compile(r"^(.+?) is affiliated with the religion of .+\.?$"), "religion"),
    (re.compile(r"^The chief executive officer of (.+?) is .+\.?$"), "ceo_of"),
    (re.compile(r"^The director of (.+?) is .+\.?$"), "director_of"),
    (re.compile(r"^(.+?) is famous for .+\.?$"), "famous_for"),
    (re.compile(r"^The headquarters of (.+?) is located in the city of .+\.?$"), "hq_of"),
    (re.compile(r"^The name of the current head of (.+?) government is .+\.?$"), "head_of_gov"),
    (re.compile(r"^The name of the current head of (.+?) is .+\.?$"), "head_of"),
    (re.compile(r"^(.+?) was born in the city of .+\.?$"), "born_in_city"),
    (re.compile(r"^(.+?) works in the field of .+\.?$"), "works_in_field"),
    (re.compile(r"^The author of (.+?) is .+\.?$"), "author_of"),
    (re.compile(r"^(.+?) was created in the country of .+\.?$"), "created_in_country"),
    (re.compile(r"^(.+?) plays the position of .+\.?$"), "plays_position"),
    (re.compile(r"^The type of music that (.+?) plays is .+\.?$"), "music_type"),
    (re.compile(r"^The country (.+?) is in .+\.?$"), "country_in"),
    (re.compile(r"^The university where (.+?) was educated is .+\.?$"), "educated_at"),
    (re.compile(r"^(.+?) worked in the city of .+\.?$"), "worked_in_city"),
    (re.compile(r"^The company that produced (.+?) is .+\.?$"), "produced_by"),
    (re.compile(r"^(.+?) was born in .+\.?$"), "born_in"),
]


_FACT_LINE = re.compile(r"^\s*(\d+)\.\s*(.*)$")


def _keyize(text: str) -> tuple[str, str] | None:
    text = text.strip()
    for pat, pred in _PATTERNS:
        m = pat.match(text)
        if m:
            return (pred, m.group(1).strip().rstrip(",."))
    return None


def consolidate(context: str) -> tuple[str, dict]:
    """Apply (subject, predicate) last-write-wins to a numbered-fact haystack.

    Returns (new_context, stats) where stats has 'n_in', 'n_kept', 'n_dropped'.
    Non-templated lines and non-numbered lines pass through unchanged.
    """
    lines = context.split("\n")
    facts: list[tuple[int, int, str]] = []  # (line_idx, fact_id, statement)
    for i, ln in enumerate(lines):
        m = _FACT_LINE.match(ln.strip())
        if m:
            facts.append((i, int(m.group(1)), m.group(2)))

    groups: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for line_idx, fid, stmt in facts:
        key = _keyize(stmt)
        if key is not None:
            groups.setdefault(key, []).append((fid, line_idx))

    drop_line_idxs: set[int] = set()
    for key, items in groups.items():
        if len(items) > 1:
            max_fid = max(fid for fid, _ in items)
            for fid, line_idx in items:
                if fid != max_fid:
                    drop_line_idxs.add(line_idx)

    kept_lines = [ln for i, ln in enumerate(lines) if i not in drop_line_idxs]
    stats = {
        "n_lines_in": len(lines),
        "n_facts_in": len(facts),
        "n_lines_dropped": len(drop_line_idxs),
        "n_facts_kept": len(facts) - len(drop_line_idxs),
    }
    return "\n".join(kept_lines), stats


class LWWConsolidatedBM25RAG(BM25RAG):
    """BM25 RAG over a haystack consolidated with (subject, predicate) LWW."""

    name = "lww_consolidated_bm25_rag"

    def ingest(self, context: str) -> None:
        consolidated, stats = consolidate(context)
        self._last_consolidation_stats = stats
        super().ingest(consolidated)
