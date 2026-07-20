"""
Transformer-Based Embedder — Semantic Understanding via Neural Networks

Upgrades Cortex from lexical similarity (spectral hash projection) to
genuine semantic understanding. "My golden retriever Max" and "I love
my dog" now register as highly similar, even with zero word overlap.

Uses sentence-transformers under the hood. The default model
(all-MiniLM-L6-v2) is 80MB, runs on CPU in ~10-30ms per embed,
and produces 384-dimensional vectors.

This is an OPTIONAL dependency. Cortex stays zero-dependency by default
(BuiltinEmbedder). Install sentence-transformers only if you want
transformer-quality embeddings:

    pip install sentence-transformers

Usage:
    from cortex.embedding.transformer import TransformerEmbedder

    embedder = TransformerEmbedder()  # loads all-MiniLM-L6-v2
    engine = CortexEngine(embedder=embedder)

    # Or via config (auto-created by engine):
    config = CortexConfig(
        embedding=EmbeddingConfig(embedder_type="transformer")
    )
    engine = CortexEngine(config)
"""

from __future__ import annotations

import math
from typing import Any


class TransformerEmbedder:
    """Sentence-transformer embedder for high-quality semantic search.

    Satisfies the Embedder protocol. Vectors are L2-normalized so
    dot product equals cosine similarity (same convention as
    BuiltinEmbedder).
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        device: str = "cpu",
        batch_size: int = 32,
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise ImportError(
                "TransformerEmbedder requires the sentence-transformers package.\n"
                "Install it with: pip install sentence-transformers"
            ) from None

        self._model = SentenceTransformer(model_name, device=device)
        self._batch_size = batch_size
        self.dimensions: int = self._model.get_embedding_dimension()

    def embed(self, text: str) -> list[float]:
        if not text.strip():
            return [0.0] * self.dimensions
        vec = self._model.encode(
            text, normalize_embeddings=True, show_progress_bar=False,
        )
        return vec.tolist()

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        # Match embed() semantics: whitespace-only text -> zero vector.
        # Encode only non-empty strings, then re-interleave zero vectors
        # so the output order matches the input.
        non_empty_idx = [i for i, t in enumerate(texts) if t.strip()]
        zero = [0.0] * self.dimensions
        if not non_empty_idx:
            return [zero] * len(texts)
        results = self._model.encode(
            [texts[i] for i in non_empty_idx],
            normalize_embeddings=True,
            batch_size=self._batch_size,
            show_progress_bar=False,
        )
        out: list[list[float]] = [zero] * len(texts)
        for slot, vec in zip(non_empty_idx, results):
            out[slot] = vec.tolist()
        return out

    def similarity(self, vec1: list[float], vec2: list[float]) -> float:
        if len(vec1) != len(vec2):
            return 0.0
        dot = sum(a * b for a, b in zip(vec1, vec2))
        return max(-1.0, min(1.0, dot))

    def update_idf(self, text: str) -> None:
        pass

    def get_idf_state(self) -> dict[str, Any]:
        return {}

    def set_idf_state(self, state: dict[str, Any]) -> None:
        pass
