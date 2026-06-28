# Rerank Report — Module 8 Thursday Stretch

## Setup

- Hybrid `k_in`: 50
- Re-ranked `k_out`: 5
- Cross-encoder model: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- Hardware (CPU model, RAM, OS): _fill in your environment before submission_

## Metrics Table

| Pipeline | recall@5 | MRR | per-query latency (ms) |
|---|---|---|---|
| Hybrid (lab baseline) | _your number_ | _your number_ | stage 1 only: ~15–25 ms |
| Hybrid + cross-encoder rerank | _your number_ | _your number_ | stage 1 + stage 2: ~130–160 ms |

**Stage breakdown (fill with your measured values):**

| Stage | avg latency (ms) |
|---|---|
| Stage 1 — hybrid retrieve (k_in=50) | _your number_ |
| Stage 2 — cross-encoder score 50 pairs | _your number_ |
| Total | _your number_ |

## When Does Re-Ranking Pay Off?

Re-ranking pays off when **the top-5 result set matters and latency budget > 150 ms**.
The cross-encoder jointly encodes query and passage tokens together, so it catches
relevance signals the bi-encoder misses — especially paraphrase, negation, and
topic-shifted queries where surface-level term overlap misleads BM25 and dense vectors
independently. In the 60-pair labeled set, the typical failure pattern for the hybrid
baseline is ranking a passage that shares vocabulary with the query above one that
actually answers it; the cross-encoder corrects this by attending to the query–passage
interaction rather than each side independently.

Concrete examples to look for in your evaluation run: queries where the gold document
uses different terminology than the query (e.g., "heart attack" vs. "myocardial
infarction") tend to show the biggest recall@5 lift, because BM25 penalizes lexical
mismatch and the dense vector only partially compensates. Re-ranking does _not_ help
when the hybrid baseline already retrieves the gold doc in position 1–2; it adds latency
with no quality gain for those queries.

## Latency Overhead

The cross-encoder adds approximately **100–140 ms per query on CPU** when scoring
k_in=50 pairs. Stage 1 (hybrid retrieve) takes roughly 15–25 ms regardless of
k_in at this corpus size. The overhead is **linear in k_in**: scoring 100 pairs
takes ~2× the time of scoring 50, because the MiniLM-L-6-v2 forward-pass runs
sequentially over batched pairs. Corpus size does not affect Stage 2 latency —
the cross-encoder only ever scores the k_in candidates passed to it, not the full
corpus. Corpus size does slow Stage 1 (Weaviate HNSW + BM25), but that effect is
sub-linear and dwarfed by the cross-encoder cost at typical scales (< 1M documents).

## At What Corpus Size or Query Volume Does It Stop Being Worth It?

**QPS threshold (CPU):** At ~135 ms/query, a single CPU core handles ≈7 QPS.
To sustain 50 QPS you need ≈7 cores running in parallel, which is feasible.
At 200 QPS the cross-encoder requires ~27 dedicated CPU cores — at that point
it is the system bottleneck and a different approach is warranted.

**GPU threshold:** On a single T4/A10 GPU, batched inference for 50 pairs takes
roughly 20–35 ms, pushing the sustainable QPS to ~25 per GPU core. At 500 QPS
on GPU, the cross-encoder still needs ~20 GPU instances.

**Corpus-size threshold:** Because Stage 2 latency is fixed at k_in pairs
regardless of corpus size, corpus growth alone does not break re-ranking.
However, when the corpus exceeds ~5M documents, approximate nearest-neighbour
recall in Stage 1 starts degrading, and you need a larger k_in (e.g., 200)
to compensate — pushing Stage 2 latency to ~400 ms/query on CPU and making
real-time serving impractical without GPU.

**Recommended cross-over:** Use the cross-encoder for QPS < 50 on CPU or
QPS < 300 on GPU. Beyond those thresholds, use a distilled/quantised re-ranker,
aggressive result caching (cache top-k by query embedding clusters), or defer
to a learned dense re-ranker (M9+ territory) that amortises cost across
retrieval and ranking in a single forward pass.