"""Lightweight, dependency-free BM25 keyword search + reciprocal rank fusion.

Combines exact keyword matches (form codes, dates, names, phone numbers) with
semantic vector retrieval so exact policy terms are never missed.
"""
import math
import re
from collections import Counter

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall((text or "").lower())


def bm25_scores(query: str, docs: list[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
    """Compute Okapi BM25 scores for query against a list of document texts."""
    n = len(docs)
    if n == 0:
        return []
    tokenized = [tokenize(d) for d in docs]
    avg_len = sum(len(t) for t in tokenized) / n or 1.0
    df: Counter = Counter()
    for tokens in tokenized:
        df.update(set(tokens))

    scores = [0.0] * n
    for term in tokenize(query):
        freq = df.get(term, 0)
        if not freq:
            continue
        # BM25 IDF with non-negative smoothing.
        idf = math.log(1.0 + (n - freq + 0.5) / (freq + 0.5))
        for i, tokens in enumerate(tokenized):
            tf = tokens.count(term)
            if not tf:
                continue
            denom = tf + k1 * (1.0 - b + b * (len(tokens) / avg_len))
            scores[i] += idf * (tf * (k1 + 1.0)) / denom
    return scores


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Fuse ranked ID lists via RRF: higher fused score is better."""
    scores: dict[str, float] = {}
    for ranked in rankings:
        for rank, item_id in enumerate(ranked):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
