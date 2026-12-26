"""Embedding backends.

Default: the bundled local `all-MiniLM-L6-v2` sentence-transformer (384-dim),
which runs fully offline — no Hugging Face download required.
Fallback: deterministic offline hashed embeddings if the local model is absent.
"""
import hashlib
import math
import os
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
    """Load the bundled local sentence-transformer, never touching the network."""
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(settings.local_model_dir, local_files_only=True)


def _local_model_available() -> bool:
    return os.path.isfile(os.path.join(settings.local_model_dir, "modules.json"))


def _feature_weights(text: str) -> Counter:
    words = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 1]
    features = Counter()
    for word in words:
        if word not in _STOPWORDS:
            features["w:" + word] += 1.0
        padded = f"^{word}$"
        for i in range(len(pad := padded) - 2):
            features["t:" + pad[i:i + 3]] += 0.35
    return features


def _hashed_embedding(text: str) -> list[float]:
    vector = [0.0] * DIMENSIONS
    for feature, weight in _feature_weights(text).items():
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        bucket = int.from_bytes(digest[:4], "big") % DIMENSIONS
        sign = 1.0 if digest[4] & 1 else -1.0
        vector[bucket] += sign * (1.0 + math.log(weight))
    norm = math.sqrt(sum(v * v for v in vector))
    return [v / norm for v in vector] if norm else vector


def embed_texts(texts: list[str]) -> list[list[float]]:
    if settings.embedding_backend != "hashed" and _local_model_available():
        vectors = get_model().encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return vectors.tolist()
    return [_hashed_embedding(text) for text in texts]


def embed_query(text: str) -> list[float]:
    return embed_texts([text])[0]
