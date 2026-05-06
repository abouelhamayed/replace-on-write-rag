# replace-on-write-rag

> Replace-on-write memory doubles multi-hop counterfactual QA accuracy.
> A reproduction repo for the result `6.25% → 12.25%` on
> MemoryAgentBench's multi-hop FactConsolidation set (n = 400).

This repo contains the full reproduction of the headline benchmark
result and its supporting case-study ablation. It is intentionally
small — two adapters (~250 lines of Python) plus a thin benchmark
harness — so the architectural claim can be audited end to end.

The accompanying blog post is at
[`docs/BLOG.md`](docs/BLOG.md).

## What this repo measures

We compare two ingest policies for an otherwise-identical RAG
pipeline (BM25 over 4096-char chunks, top-5 retrieved,
`Qwen3-14B-Instruct` at temperature 0):

- **`bm25_rag` (lossless).** Append-only ingest. Every observation
  is added to the index. This is the design point of every
  "RAG over agent history" we are aware of.
- **`lww_consolidated_bm25_rag` (replace-on-write).** Before
  chunking, run a deterministic last-write-wins pass: each
  numbered-fact line is matched against 28 relation templates
  (`X is married to Y`, `The capital of X is Y`, …); within each
  (predicate, subject) group, only the highest-id fact is retained.
  No LLM is consulted at ingest. Lines that don't match any
  template pass through unchanged.

Headline numbers (see §4 below for the full breakdown):

| Tier | Lossless | LWW-consolidated | Δ |
|------|:---:|:---:|:---:|
| `mh_6k` (≈26 K chars) | 6.0% | **29.0%** | **+23.0 pp** |
| `mh_32k` | 8.0% | 11.0% | +3.0 pp |
| `mh_64k` | 8.0% | 7.0% | −1.0 pp |
| `mh_262k` (≈1.1 M chars) | 3.0% | 2.0% | −1.0 pp |
| **Total (n = 400)** | **6.25%** | **12.25%** | **+6.0 pp** |

## Hardware and software prerequisites

- **GPU.** Tested on 1× RTX A6000 (48 GB), CUDA 12.8.
  `Qwen3-14B-Instruct` in BF16 is ~28 GB, so you need ≥ 30 GB of
  free GPU memory to run the bundled `local_oai_server.py` shim.
  Smaller GPUs can still reproduce the numbers if you point the
  runner at an external endpoint that serves the same model.
- **Python.** 3.10 or newer. We use 3.12.
- **Disk.** ~30 GB for HuggingFace model and dataset caches.
- **Network.** Access to `huggingface.co` for first-run downloads
  of the dataset and model weights.

## 1. Install

```bash
git clone https://github.com/abouelhamayed/replace-on-write-rag.git
cd replace-on-write-rag
python -m venv .venv && source .venv/bin/activate

# Core install (just the runner + adapters):
pip install -e .

# If you also want to host the model locally with the bundled shim:
pip install -e '.[server]'
```

The core install only needs `numpy / pandas / pyarrow /
huggingface_hub / openai`. The `[server]` extras pull in `torch /
transformers / fastapi / uvicorn`, which are only needed if you plan
to run the bundled `scripts/local_oai_server.py`. If you already
have an OpenAI-style endpoint serving Qwen3-14B + BGE-small, skip
the server extras and point the runner at it via the
`LWWRAG_ENDPOINT` environment variable.

## 2. Start an OpenAI-compatible model server

The runner expects an OpenAI-compatible HTTP endpoint serving:
- a chat-completion model `qwen3-14b-instruct` (label) backed by
  `Qwen/Qwen3-14B-Instruct` weights
- an embedding model `bge-small-en-v1.5` backed by `BAAI/bge-small-en-v1.5`

This repo bundles a self-contained shim built on FastAPI +
transformers. To run it on the same host as the benchmark:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python scripts/local_oai_server.py --port 9090
```

This loads both models onto the GPU once and serves them at
`http://localhost:9090/v1`. First startup downloads the weights
(~30 GB to `~/.cache/huggingface/hub`). Leave it running in a
separate shell.

You can verify the server is healthy with:

```bash
curl http://localhost:9090/v1/models
# {"object":"list","data":[{"id":"qwen3-14b-instruct",...},{"id":"bge-small-en-v1.5",...}]}
```

If you'd rather use vLLM / OpenAI / a managed endpoint, set
`LWWRAG_ENDPOINT`, `LWWRAG_CHAT_MODEL`, and `LWWRAG_EMBED_MODEL` to
override the defaults — the rest of the pipeline doesn't care.

## 3. Reproduce the benchmark (n = 400)

In a second shell (with the shim still running):

```bash
python scripts/run_benchmark.py
```

This runs the full multi-hop FactConsolidation set: 4 context-size
tiers × 100 questions × 2 systems = 800 model calls (plus 800
LLM-judge calls for grading). On an A6000 with the shim co-located,
this takes about 30–35 minutes end to end. Outputs land in
`results/lww-vs-lossless/`:

```
results/lww-vs-lossless/
├── results_bm25_rag.jsonl                       # one record per question
├── results_lww_consolidated_bm25_rag.jsonl
├── summary_bm25_rag.json
├── summary_lww_consolidated_bm25_rag.json
└── summary_all.json
```

Each record contains the question, the gold answer(s), the system's
prediction, the LLM-judge score (0/1), and timings.

For a faster smoke test (one tier, fewer questions):

```bash
python scripts/run_benchmark.py \
    --source-filter "factconsolidation_mh_6k" \
    --max-questions-per-row 20
```

## 4. Compare results per question

Once the run finishes:

```bash
python scripts/compare_results.py
```

Output (your numbers should match these to within a couple of
questions; the LLM and the LLM-judge are both deterministic at
temperature 0, but small numerical drift across CUDA/transformers
versions is possible):

```
========================================================================
  source                                baseline        LWW        Δ
========================================================================
  factconsolidation_mh_262k              3/100 = 3.0%     2/100 = 2.0%    -1.0pp
  factconsolidation_mh_32k               8/100 = 8.0%    11/100 =11.0%    +3.0pp
  factconsolidation_mh_64k               8/100 = 8.0%     7/100 = 7.0%    -1.0pp
  factconsolidation_mh_6k                6/100 = 6.0%    29/100 =29.0%   +23.0pp
------------------------------------------------------------------------
  TOTAL                                 25/400 = 6.2%    49/400 =12.2%    +6.0pp

  LWW wins (LWW correct, baseline wrong):  39
  LWW losses (baseline correct, LWW wrong): 15
  Both right: 10
  Both wrong: 336
```

The script also prints a few sample wins (e.g. *"Country of origin
of the sport that the New Firm is related to"* — baseline →
**England**, LWW → **Japan** (gold)).

## 5. Reproduce the case-study ablation (§4 of the blog)

The blog explains *why* a regex consolidator produces a benchmark
gain by examining one failing instance and running a 6-fact
controlled prompt-construction ablation. Reproduce that table with:

```bash
python scripts/case_study_ablation.py
```

This sends 7 prompts to the shim. Expected output:

```
  ✓ gold    [E1   G only]                'Mansourah, Algeria.'
  ✗ prior   [E2   P only]                'Moscow.'
  ✗ prior   [E3   G ∪ P sorted by id]    "...Moscow."
  ✗ prior   [E3'  G ∪ P prior-then-gold] 'Moscow.'
  ✗ prior   [E3'' G ∪ P gold-then-prior] 'Moscow.'
  ✓ gold    [E4   G ∪ D_100]             'Mansourah, Algeria.'
  ✗ prior   [E5   G ∪ P ∪ D_100]         'Moscow.'
```

E3/E3'/E3'' is the decisive cell: with no other content in the
prompt at all, six facts in any of three orderings produce the
prior-chain answer. The operative variable is *chain coexistence*,
not noise.

## Repository layout

```
replace-on-write-rag/
├── README.md                          # This file
├── requirements.txt
├── LICENSE
├── docs/
│   └── BLOG.md                        # The accompanying blog post
├── lwwrag/
│   ├── adapters/
│   │   ├── bm25_rag.py                # The lossless baseline (~96 lines)
│   │   └── lww_consolidated_rag.py    # The replace-on-write adapter (~118 lines)
│   ├── chunking.py                    # Chunking
│   ├── llm.py                         # OpenAI-style client
│   ├── judge.py                       # LLM-as-judge for grading
│   ├── loaders.py                     # MemoryAgentBench parquet loader
│   ├── metrics.py                     # Aggregate accuracy + per-source breakdown
│   └── runner.py                      # Adapter ↔ benchmark glue
└── scripts/
    ├── local_oai_server.py            # Bundled OpenAI-compatible shim
    ├── run_benchmark.py               # Reproduce the n=400 result
    ├── compare_results.py             # Per-question delta analysis
    └── case_study_ablation.py         # Reproduce the §4 6-fact ablation
```

## Where the consolidator lives

[`lwwrag/adapters/lww_consolidated_rag.py`](lwwrag/adapters/lww_consolidated_rag.py)
is the entire architectural change — ~150 lines of regex over a
list of templates, a single deterministic pass over each haystack
at ingest, no model in the loop.

```python
# Sketch:
groups = {}
for fid, statement in parsed_facts:
    key = match_one_of_28_templates(statement)   # (predicate, subject) or None
    if key is not None:
        groups.setdefault(key, []).append(fid)

# Drop everything except the max id within each group:
drops = {fid for ids in groups.values() if len(ids) > 1
         for fid in ids if fid != max(ids)}
```

## Citing

If you use this repo, please cite the blog post:

> AbouElhamayed, A. *Replace-on-write memory doubles multi-hop
> counterfactual QA accuracy.* 2026.
> https://github.com/abouelhamayed/replace-on-write-rag

## Acknowledgements

- The benchmark is [MemoryAgentBench](https://huggingface.co/datasets/ai-hyz/MemoryAgentBench)
  (Hu, Wang & McAuley, ICLR 2026); the FactConsolidation data is
  derived from MQuAKE counterfactual edit pairs (Zhong et al., 2023).
- Models: `Qwen/Qwen3-14B-Instruct`, `BAAI/bge-small-en-v1.5`.

## License

[MIT](LICENSE).
