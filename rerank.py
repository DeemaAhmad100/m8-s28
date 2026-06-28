"""Module 8 — Thursday Stretch (Honors Track): Cross-Encoder Re-Ranking.

Add a cross-encoder re-ranking stage to the lab's hybrid retriever and
evaluate the cost/benefit. Cross-encoders score (query, passage) pairs
jointly rather than independently — they produce a more discriminative
ranking, but at a real latency cost.

Use cross-encoder/ms-marco-MiniLM-L-6-v2 from sentence-transformers.
"""

from __future__ import annotations

import numpy as np
import weaviate

from retrieval_helpers import hybrid_search, CLASS_NAME
from sentence_transformers import CrossEncoder

CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Load once at import time — avoids reloading the model on every query call,
# which would add ~1-2 s overhead per query.
_cross_encoder = CrossEncoder(CROSS_ENCODER_MODEL)


def cross_encoder_rerank(query: str, candidates: list[dict], k_out: int = 5) -> list[str]:
    """Re-rank a candidate list using a cross-encoder.

    `candidates` is a list of {"doc_id": str, "text": str} (or a similar
    schema providing the text to score). Score each (query, candidate.text)
    pair; sort descending; return the top-`k_out` doc_id strings.

    Args:
        query:      The user query string.
        candidates: List of dicts with keys "doc_id" (str) and "text" (str).
        k_out:      Number of top results to return after re-ranking.

    Returns:
        List of doc_id strings sorted by cross-encoder score descending,
        length = min(k_out, len(candidates)).
    """
    if not candidates:
        return []

    # Build (query, passage_text) pairs — one per candidate
    pairs = [(query, c["text"]) for c in candidates]

    # ce.predict returns a numpy array of relevance scores (higher = more relevant)
    scores: np.ndarray = _cross_encoder.predict(pairs)

    # argsort ascending, reverse for descending, take top k_out indices
    top_indices = np.argsort(scores)[::-1][:k_out]

    return [candidates[i]["doc_id"] for i in top_indices]


def rerank_search(
    client: weaviate.Client,
    query: str,
    embedder,
    k_in: int = 50,
    k_out: int = 5,
) -> list[str]:
    """Two-stage retriever: hybrid retrieve k_in, cross-encoder re-rank to k_out.

    Stage 1: hybrid_search(client, query, k_in, embedder, alpha=0.5) -> list[doc_id]
    Stage 2: resolve each doc_id back to its text from Weaviate
    Stage 3: cross_encoder_rerank(query, candidates, k_out)

    Return the ordered list of doc_id strings, length <= k_out.
    """
    # ── Stage 1: Hybrid retrieval ─────────────────────────────────────────
    # Returns list[str] of doc_id strings, length <= k_in
    candidate_ids: list[str] = hybrid_search(client, query, k_in, embedder, alpha=0.5)

    if not candidate_ids:
        return []

    # ── Stage 2: Resolve doc_ids → {"doc_id": ..., "text": ...} ──────────
    # Weaviate v3 API: fetch each doc by its doc_id field using BM25 field filter.
    # CLASS_NAME = "Post" (from retrieval_helpers.py)
    candidates: list[dict] = []
    for doc_id in candidate_ids:
        result = (
            client.query
            .get(CLASS_NAME, ["doc_id", "text"])
            .with_where({
                "path": ["doc_id"],
                "operator": "Equal",
                "valueText": doc_id,
            })
            .with_limit(1)
            .do()
        )
        items = result.get("data", {}).get("Get", {}).get(CLASS_NAME, []) or []
        if items:
            candidates.append({
                "doc_id": items[0]["doc_id"],
                "text":   items[0]["text"],
            })

    if not candidates:
        return []

    # ── Stage 3: Cross-encoder re-ranking ────────────────────────────────
    return cross_encoder_rerank(query, candidates, k_out)