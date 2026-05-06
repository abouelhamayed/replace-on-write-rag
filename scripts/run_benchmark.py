"""Run lossless `bm25_rag` and replace-on-write `lww_consolidated_bm25_rag`
on MemoryAgentBench's multi-hop FactConsolidation set.

Default invocation reproduces the headline result of the blog
(n = 400 questions across `mh_6k`, `mh_32k`, `mh_64k`, `mh_262k`):

    python scripts/run_benchmark.py

Use `--source-filter` to scope to a single tier (much faster iteration).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from lwwrag.adapters.bm25_rag import BM25RAG
from lwwrag.adapters.lww_consolidated_rag import LWWConsolidatedBM25RAG
from lwwrag.llm import LLM, LLMConfig
from lwwrag.loaders import load_subtask
from lwwrag.metrics import summarize
from lwwrag.runner import run_adapter_on_rows


_SYSTEMS = {
    "bm25_rag": BM25RAG,
    "lww_consolidated_bm25_rag": LWWConsolidatedBM25RAG,
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--subtask",
        default="Conflict_Resolution",
        help="MemoryAgentBench subtask. Default reproduces the blog.",
    )
    ap.add_argument(
        "--source-filter",
        default="factconsolidation_mh_*",
        help='Glob over `metadata.source` (default: all 4 multi-hop tiers).',
    )
    ap.add_argument(
        "--systems",
        default="bm25_rag,lww_consolidated_bm25_rag",
        help="Comma-separated subset of {bm25_rag, lww_consolidated_bm25_rag}.",
    )
    ap.add_argument("--endpoint", default="http://127.0.0.1:9090/v1")
    ap.add_argument("--chat-model", default="qwen3-14b-instruct")
    ap.add_argument("--embed-model", default="bge-small-en-v1.5")
    ap.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Cap rows used (1 row = 100 questions on this benchmark).",
    )
    ap.add_argument(
        "--max-questions-per-row",
        type=int,
        default=None,
        help="Cap questions per row (useful for smoke tests).",
    )
    ap.add_argument("--out-dir", default="results/lww-vs-lossless")
    args = ap.parse_args()

    cfg = LLMConfig(
        endpoint=args.endpoint,
        chat_model=args.chat_model,
        embed_model=args.embed_model,
    )
    llm = LLM(cfg)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = list(load_subtask(args.subtask, source_filter=args.source_filter))
    if args.max_rows is not None:
        rows = rows[: args.max_rows]
    print(
        f"[run] subtask={args.subtask} source_filter={args.source_filter} "
        f"rows={len(rows)}"
    )
    for r in rows:
        print(
            f"   - {r.source} row={r.row_idx} ctx={len(r.context):>9} chars  "
            f"q={len(r.questions)}"
        )

    sys_names = [s.strip() for s in args.systems.split(",") if s.strip()]
    all_summaries: dict[str, dict] = {}
    for name in sys_names:
        cls = _SYSTEMS.get(name)
        if cls is None:
            print(f"[run] unknown system {name}; skipping")
            continue
        print(f"\n=== {name} ===")
        adapter = cls(llm=llm)
        out_path = out_dir / f"results_{name}.jsonl"
        if out_path.exists():
            out_path.unlink()
        t0 = time.time()
        results = run_adapter_on_rows(
            adapter=adapter,
            rows=rows,
            judge_llm=llm,
            out_path=out_path,
            max_questions_per_row=args.max_questions_per_row,
        )
        elapsed = time.time() - t0
        summary = summarize(results)
        summary["elapsed_seconds"] = elapsed
        all_summaries[name] = summary
        (out_dir / f"summary_{name}.json").write_text(json.dumps(summary, indent=2))
        print(
            f"\n[{name}] {elapsed:.1f}s | n={summary['n']} acc={summary['accuracy']:.3f}"
            " | by_source: "
            + " ".join(f"{s}={v['accuracy']:.3f}" for s, v in summary["by_source"].items())
        )

    (out_dir / "summary_all.json").write_text(json.dumps(all_summaries, indent=2))
    print(f"\n[run] all summaries → {out_dir / 'summary_all.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
