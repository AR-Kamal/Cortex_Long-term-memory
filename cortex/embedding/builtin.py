"""
Built-in Embedding System — Spectral Hash Projection

This is the heart of Cortex's zero-dependency semantic search.
No ML models, no API calls, no GPU needed. Sub-millisecond embedding.

How it works (Johnson-Lindenstrauss inspired):
1. Text → character n-grams + word tokens + bigrams
2. Each token → FNV-1a hash → position in sparse high-dim vector
3. Apply TF-IDF-like weighting based on running statistics
4. Project sparse vector → dense low-dim vector via seeded random matrix
5. L2-normalize the result

The random projection preserves cosine distances surprisingly well
(Johnson-Lindenstrauss lemma). Quality won't match a trained transformer
model, but it's instant and works for any language/domain.

For production use with higher quality, swap in the TransformerEmbedder.
"""

from __future__ import annotations

import hashlib
import math
import struct
from typing import Any

from ..utils.text import char_ngrams, tokenize_no_stop, extract_bigrams


class BuiltinEmbedder:
    """Zero-dependency text embedder using spectral hash projection.

    The projection matrix is generated deterministically from a seed,
    so the same text always produces the same embedding.

    Projection rows are computed lazily — only rows actually needed by
    the tokens in each text are computed, then cached. This makes
    initialization instant instead of ~2 seconds.
    """

    _MAX_IDF_TOKENS = 100_000

    def __init__(
        self,
        dimensions: int = 256,
        num_hash_features: int = 8192,
        ngram_range: tuple[int, int] = (2, 4),
        use_bigrams: bool = True,
        seed: int = 42,
    ) -> None:
        self.dimensions = dimensions
        self.num_features = num_hash_features
        self.ngram_range = ngram_range
        self.use_bigrams = use_bigrams
        self.seed = seed

        # Lazy projection matrix cache: computed per-row on demand
        self._projection_cache: dict[int, list[tuple[int, float]]] = {}
        self._scale = math.sqrt(3.0)

        # Running document frequency for IDF approximation
        self._doc_count = 0
        self._token_doc_freq: dict[str, int] = {}

    def embed(self, text: str) -> list[float]:
        """Embed a text string into a fixed-size vector.

        Returns a unit-normalized vector of self.dimensions floats.
        """
        if not text.strip():
            return [0.0] * self.dimensions

        # Step 1: Extract multi-granularity tokens
        tokens = self._tokenize(text)
        if not tokens:
            return [0.0] * self.dimensions

        # Step 2: Build sparse hash vector with TF weighting
        sparse_vec = self._hash_tokens(tokens)

        # Step 3: Project to dense low-dimensional space
        dense = self._project(sparse_vec)

        # Step 4: L2-normalize
        return self._normalize(dense)

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed multiple texts efficiently."""
        return [self.embed(t) for t in texts]

    def similarity(self, vec1: list[float], vec2: list[float]) -> float:
        """Cosine similarity between two embedding vectors."""
        if len(vec1) != len(vec2):
            return 0.0
        dot = sum(a * b for a, b in zip(vec1, vec2))
        # Vectors are already normalized, so dot product = cosine similarity
        return max(-1.0, min(1.0, dot))

    def update_idf(self, text: str) -> None:
        """Update document frequency statistics for better IDF weighting.

        Call this for each document you add to improve embedding quality.
        Prunes rare tokens when the vocabulary exceeds _MAX_IDF_TOKENS.
        """
        tokens = set(self._tokenize(text))
        self._doc_count += 1
        for token in tokens:
            self._token_doc_freq[token] = self._token_doc_freq.get(token, 0) + 1

        if len(self._token_doc_freq) > self._MAX_IDF_TOKENS:
            # Keep the most frequent tokens (they contribute most to IDF)
            keep = self._MAX_IDF_TOKENS * 3 // 4
            by_freq = sorted(
                self._token_doc_freq.items(), key=lambda kv: kv[1], reverse=True,
            )
            self._token_doc_freq = dict(by_freq[:keep])

    def get_idf_state(self) -> dict[str, Any]:
        """Serialize IDF statistics for persistence.

        Call this before shutting down to save state, then restore
        with set_idf_state() on next startup. Without this, embeddings
        will drift across restarts because IDF weights reset.
        """
        return {
            "doc_count": self._doc_count,
            "token_doc_freq": self._token_doc_freq,
        }

    def set_idf_state(self, state: dict[str, Any]) -> None:
        """Restore IDF statistics from a previously saved state."""
        self._doc_count = state.get("doc_count", 0)
        self._token_doc_freq = state.get("token_doc_freq", {})

    def _tokenize(self, text: str) -> list[str]:
        """Multi-granularity tokenization."""
        tokens = []

        # Character n-grams (language-agnostic, typo-tolerant)
        tokens.extend(char_ngrams(text, *self.ngram_range))

        # Word tokens (semantic meaning)
        words = tokenize_no_stop(text)
        tokens.extend(words)

        # Word bigrams (phrase-level meaning)
        if self.use_bigrams and len(words) >= 2:
            tokens.extend(extract_bigrams(words))

        return tokens

    def _hash_tokens(self, tokens: list[str]) -> dict[int, float]:
        """Hash tokens into a sparse vector with TF-IDF weighting."""
        sparse: dict[int, float] = {}
        token_counts: dict[str, int] = {}

        for token in tokens:
            token_counts[token] = token_counts.get(token, 0) + 1

        total_tokens = len(tokens)

        for token, count in token_counts.items():
            # FNV-1a hash for good distribution
            h = self._fnv1a_hash(token) % self.num_features

            # TF component
            tf = count / total_tokens

            # IDF component (use running stats or default)
            if self._doc_count > 0:
                df = self._token_doc_freq.get(token, 0)
                idf = math.log((self._doc_count + 1) / (df + 1)) + 1.0
            else:
                # Without IDF data, use a length-based heuristic:
                # longer tokens are more specific
                idf = 1.0 + min(len(token) / 10, 1.0)

            weight = tf * idf
            # Accumulate (handles hash collisions by addition)
            sparse[h] = sparse.get(h, 0) + weight

        return sparse

    def _get_projection_row(self, feature_idx: int) -> list[tuple[int, float]]:
        """Get (or lazily compute) one row of the projection matrix.

        Rows are computed on-demand and cached. This avoids the 2+ second
        startup cost of precomputing all 8192 * 256 entries, while producing
        identical results (same seed_hash, same values).
        """
        row = self._projection_cache.get(feature_idx)
        if row is not None:
            return row

        entries = []
        for j in range(self.dimensions):
            h = self._seed_hash(feature_idx, j)
            # Achlioptas (2003) sparse random projection:
            # P(+1) = 1/6, P(0) = 2/3, P(-1) = 1/6
            if h % 6 == 0:
                entries.append((j, self._scale))
            elif h % 6 == 1:
                entries.append((j, -self._scale))

        self._projection_cache[feature_idx] = entries
        return entries

    def _project(self, sparse_vec: dict[int, float]) -> list[float]:
        """Project sparse high-dim vector to dense low-dim vector.

        Uses lazily-computed projection rows — only rows referenced
        by the sparse vector are ever computed.
        """
        result = [0.0] * self.dimensions

        for feature_idx, weight in sparse_vec.items():
            for dim_idx, proj_val in self._get_projection_row(feature_idx):
                result[dim_idx] += weight * proj_val

        return result

    def _normalize(self, vec: list[float]) -> list[float]:
        """L2-normalize a vector."""
        magnitude = math.sqrt(sum(v * v for v in vec))
        if magnitude < 1e-10:
            return [0.0] * len(vec)
        return [v / magnitude for v in vec]

    def _seed_hash(self, i: int, j: int) -> int:
        """Deterministic hash from seed and two indices."""
        data = struct.pack("<III", self.seed, i, j)
        return int.from_bytes(hashlib.md5(data).digest()[:4], "little")

    @staticmethod
    def _fnv1a_hash(text: str) -> int:
        """FNV-1a hash — fast, good distribution."""
        h = 0x811C9DC5  # FNV offset basis
        for byte in text.encode("utf-8"):
            h ^= byte
            h = (h * 0x01000193) & 0xFFFFFFFF  # FNV prime, 32-bit
        return h
