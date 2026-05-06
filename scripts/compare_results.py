"""Per-question delta analysis: LWW-consolidated vs lossless BM25-RAG.

Reads <results-dir>/results_*.jsonl produced by `run_benchmark.py` and reports:
  - Aggregate accuracy per system, per source (size tier)
  - Wins (LWW correct, lossless wrong) and losses (vice versa)
  - Sample of question-level diffs

Usage:
    python scripts/compare_results.py [--results-dir results/lww-vs-lossless]
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument(
    "--results-dir",
    default="results/lww-vs-lossless",
    help="Directory containing results_<system>.jsonl files",
)
args = ap.parse_args()
OUT_DIR = Path(args.results_dir)

def load(name):
    rows = []
    with open(OUT_DIR / f'results_{name}.jsonl') as f:
        for ln in f:
            rows.append(json.loads(ln))
    return rows

baseline = load('bm25_rag')
lww = load('lww_consolidated_bm25_rag')
print(f'  baseline rows: {len(baseline)}')
print(f'  lww rows:      {len(lww)}')

# Build keyed dicts: (source, row_idx, q_idx) → row.
# The earlier failed/restarted run left duplicates in the baseline jsonl;
# keep only the LAST occurrence per key (which corresponds to the final run).
def key(r):
    return (r['source'], r['row_idx'], r['q_idx'])

base_by_key = {}
for r in baseline:
    base_by_key[key(r)] = r
lww_by_key = {}
for r in lww:
    lww_by_key[key(r)] = r

print(f'  unique keys in baseline: {len(base_by_key)}')
print(f'  unique keys in lww:      {len(lww_by_key)}')
shared = set(base_by_key) & set(lww_by_key)
print(f'  shared keys:             {len(shared)}')

def get_correct(r):
    return bool(r.get('score', 0))

# Per-source breakdown (use only shared keys for fair compare)
by_src_base = defaultdict(lambda: [0, 0])  # [n_correct, n_total]
by_src_lww = defaultdict(lambda: [0, 0])
for k in shared:
    src = k[0]
    by_src_base[src][1] += 1
    by_src_lww[src][1] += 1
    if get_correct(base_by_key[k]):
        by_src_base[src][0] += 1
    if get_correct(lww_by_key[k]):
        by_src_lww[src][0] += 1

print()
print('='*72)
print(f'  {"source":<35s} {"baseline":>10s} {"LWW":>10s} {"Δ":>8s}')
print('='*72)
total_b = total_l = total_n = 0
for src in sorted(by_src_base):
    bn, bt = by_src_base[src]
    ln, lt = by_src_lww[src]
    b_acc = bn / bt if bt else 0
    l_acc = ln / lt if lt else 0
    print(f'  {src:<35s} {bn:>4d}/{bt:<4d}={b_acc:5.1%}  {ln:>4d}/{lt:<4d}={l_acc:5.1%}  {(l_acc-b_acc)*100:+6.1f}pp')
    total_b += bn; total_l += ln; total_n += bt

print('-'*72)
b_total = total_b / total_n
l_total = total_l / total_n
print(f'  {"TOTAL":<35s} {total_b:>4d}/{total_n:<4d}={b_total:5.1%}  {total_l:>4d}/{total_n:<4d}={l_total:5.1%}  {(l_total-b_total)*100:+6.1f}pp')

# Wins, losses, ties (over shared keys only)
wins, losses, both_wrong, both_right = [], [], [], []
for k in shared:
    bc = get_correct(base_by_key[k])
    lc = get_correct(lww_by_key[k])
    if lc and not bc:
        wins.append(k)
    elif bc and not lc:
        losses.append(k)
    elif bc and lc:
        both_right.append(k)
    else:
        both_wrong.append(k)

print()
print('='*72)
print(f'  LWW wins (LWW correct, baseline wrong):  {len(wins)}')
print(f'  LWW losses (baseline correct, LWW wrong): {len(losses)}')
print(f'  Both right: {len(both_right)}')
print(f'  Both wrong: {len(both_wrong)}')

# Per-source wins/losses
print()
print(f'  {"source":<35s} {"wins":>6s} {"losses":>8s}')
src_wins = defaultdict(int)
src_losses = defaultdict(int)
for k in wins:
    src_wins[k[0]] += 1
for k in losses:
    src_losses[k[0]] += 1
for src in sorted(by_src_base):
    print(f'  {src:<35s} {src_wins[src]:>6d} {src_losses[src]:>8d}')

# Sample wins for the blog
print()
print('='*72)
print('SAMPLE LWW WINS (baseline wrong → LWW right). Showing first 5:')
print('='*72)
for k in wins[:5]:
    b = base_by_key[k]; l = lww_by_key[k]
    print(f'\n  source={k[0]} row={k[1]} q={k[2]}')
    print(f'    Q: {b.get("question", "?")[:120]}')
    gold = b.get("gold", "?")
    if isinstance(gold, list): gold = "; ".join(gold)
    print(f'    Gold: {str(gold)[:120]}')
    print(f'    baseline pred: {b.get("prediction", "?")[:120]!r}')
    print(f'    LWW pred:      {l.get("prediction", "?")[:120]!r}')

print()
print('='*72)
print('SAMPLE LWW LOSSES (baseline right → LWW wrong). Showing first 3:')
print('='*72)
for k in losses[:3]:
    b = base_by_key[k]; l = lww_by_key[k]
    print(f'\n  source={k[0]} row={k[1]} q={k[2]}')
    print(f'    Q: {b.get("question", "?")[:120]}')
    gold = b.get("gold", "?")
    if isinstance(gold, list): gold = "; ".join(gold)
    print(f'    Gold: {str(gold)[:120]}')
    print(f'    baseline pred: {b.get("prediction", "?")[:120]!r}')
    print(f'    LWW pred:      {l.get("prediction", "?")[:120]!r}')
