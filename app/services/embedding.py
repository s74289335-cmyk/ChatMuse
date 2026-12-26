"""Embedding backends.

Default: a deterministic, fully offline 384-dimensional hashed text embedder
(no model download required). This keeps the app working on offline machines
and avoids the first-run Hugging Face download entirely.

Optional: set EMBEDDING_BACKEND=sentence-transformers (and pre-download the
model once with an internet connection) to use `sentence-transformers/all-MiniLM-L6-v2`.
"""
import hashlib
import math
import re
from collections import Counter
from functools import lru_cache

from app.config import settings

DIMENSIONS = 384
_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "as", "is", "are", "was", "were", "be", "been",
    "this", "that", "these", "those", "it", "its", "what", "which", "who", "when",
    "where", "why", "how", "do", "does", "did", "can", "could", "would", "should",
}


@lru_cache(maxsize=1)
def get_model():
    """Return the sentence-transformers model only when explicitly configured."""
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(settings.embedding_model, local_files_only=True)


def _feature_weights(text: str) -> Counter:
    words = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 1]
    features = Counter()
    for word in words:
        if word not in _STOPWORDS:
            features["w:" + word] += 1.0
        # Character trigrams help with typos and morphological variants.
        padded = f"^{word}$"
        for i in range(len(padded) - 2):
            features["t:" + padded[i:i + 3]] += 0.35
    return features


def _hashed_embedding(text: str) -> list[float]:
    vector = [0.0] * DIMENSIONS
    for feature, weight in _feature_weights(text).items():
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        bucket = int.from_bytes(digest[:4], "big") % DIMENSIONS
        sign = 1.0 if digest[4] & 1 else -1.0
        vector[bucket] += sign * (1.0 + math.log(weight))
    norm = math.sqrt(sum(v * v for v in vector))
    if norm:
        vector = [v / norm for v in vector]
    return vector


def embed_texts(texts: list[str]) -> list[list[float]]:
    if settings.embedding_backend == "sentence-transformers":
        vectors = get_model().encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return vectors.tolist()
    return [_hashed_embedding(text) for text in texts]


def embed_query(text: str) -> list[float]:
    return embed_texts([text])[0]
