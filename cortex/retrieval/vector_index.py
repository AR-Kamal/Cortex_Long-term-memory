"""
IVF (Inverted File) Vector Index

Accelerates nearest-neighbor search from O(n) linear scan to
O(n/k * nprobe) by clustering embeddings and only searching
the closest clusters at query time.

This is the same idea behind FAISS's IndexIVFFlat — but implemented
in pure Python with zero dependencies, matching Cortex's philosophy.

How it works:
1. build() runs k-means on all embeddings to find k centroids
2. Each embedding is assigned to its nearest centroid (a "cell")
3. search() compares the query to centroids, picks the top nprobe
4. Only embeddings in those cells are compared to the query

For < 50 embeddings, uses a single cluster (equivalent to linear
scan) so small-dataset behavior is identical.
"""

from __future__ import annotations

import math
import random
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..protocols import Embedder, StorageBackend


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm < 1e-12:
        return vec
    return [x / norm for x in vec]


class IVFIndex:
    """Memory-efficient IVF vector index.

    Stores only centroids and ID lists; references embeddings from the
    caller rather than duplicating them.
    """

    def __init__(
        self,
        nprobe: int = 3,
        max_iterations: int = 10,
        seed: int = 42,
    ) -> None:
        self.nprobe = nprobe
        self.max_iterations = max_iterations
        self.seed = seed

        self._centroids: list[list[float]] = []
        self._cells: list[list[str]] = []  # cell_id → list of memory IDs
        self._n_items: int = 0
        self._built: bool = False
        self._pending: list[tuple[str, list[float]]] = []
        self._dirty: bool = False

    @property
    def needs_rebuild(self) -> bool:
        return self._dirty or (self._built and len(self._pending) > self._n_items * 0.2)

    def build(self, items: list[tuple[str, list[float]]]) -> None:
        """Build the index from a list of (id, embedding) pairs."""
        if not items:
            self._centroids = []
            self._cells = []
            self._n_items = 0
            self._built = True
            self._pending.clear()
            self._dirty = False
            return

        n = len(items)
        k = max(1, int(math.sqrt(n)))
        if n < 50:
            k = 1

        rng = random.Random(self.seed)
        initial_indices = rng.sample(range(n), min(k, n))
        centroids = [items[i][1][:] for i in initial_indices]
        dim = len(centroids[0])

        assignments: list[int] = [0] * n

        for _ in range(self.max_iterations):
            cells: list[list[int]] = [[] for _ in range(len(centroids))]

            for idx, (_, emb) in enumerate(items):
                best_c = 0
                best_sim = -2.0
                for ci, cent in enumerate(centroids):
                    sim = _dot(emb, cent)
                    if sim > best_sim:
                        best_sim = sim
                        best_c = ci
                assignments[idx] = best_c
                cells[best_c].append(idx)

            new_centroids = []
            for ci in range(len(centroids)):
                if not cells[ci]:
                    new_centroids.append(centroids[ci])
                    continue
                avg = [0.0] * dim
                for idx in cells[ci]:
                    emb = items[idx][1]
                    for d in range(dim):
                        avg[d] += emb[d]
                cnt = len(cells[ci])
                avg = [v / cnt for v in avg]
                new_centroids.append(_normalize(avg))
            centroids = new_centroids

        self._centroids = centroids
        self._cells = [[items[idx][0] for idx in cells[ci]] for ci in range(len(centroids))]
        self._n_items = n
        self._built = True
        self._pending.clear()
        self._dirty = False

    def add(self, item_id: str, embedding: list[float]) -> None:
        """Add a new item to the pending buffer."""
        self._pending.append((item_id, embedding))

    def remove(self, item_id: str) -> None:
        """Remove an item. Marks index dirty for eventual rebuild."""
        for cell in self._cells:
            if item_id in cell:
                cell.remove(item_id)
                self._n_items = max(0, self._n_items - 1)
                return
        self._pending = [(i, e) for i, e in self._pending if i != item_id]

    def invalidate(self) -> None:
        """Force a rebuild on next search."""
        self._dirty = True

    def search(
        self,
        query: list[float],
        embeddings: dict[str, list[float]],
        limit: int = 20,
        threshold: float = 0.1,
    ) -> list[tuple[str, float]]:
        """Search for nearest neighbors.

        Args:
            query: The query embedding (L2-normalized)
            embeddings: Dict of {id: embedding} for all searchable items
            limit: Max results to return
            threshold: Minimum similarity to include

        Returns:
            List of (id, similarity) sorted descending.
        """
        candidates: list[tuple[str, float]] = []

        if self._built and self._centroids:
            probe_ids = self._select_probes(query)
            for ci in probe_ids:
                if ci < len(self._cells):
                    for item_id in self._cells[ci]:
                        emb = embeddings.get(item_id)
                        if emb:
                            sim = _dot(query, emb)
                            if sim > threshold:
                                candidates.append((item_id, sim))

        for item_id, emb in self._pending:
            if item_id in embeddings:
                sim = _dot(query, embeddings[item_id])
                if sim > threshold:
                    candidates.append((item_id, sim))

        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates[:limit]

    def _select_probes(self, query: list[float]) -> list[int]:
        """Select which cells to probe for a query."""
        if len(self._centroids) <= self.nprobe:
            return list(range(len(self._centroids)))

        scored = []
        for ci, cent in enumerate(self._centroids):
            sim = _dot(query, cent)
            scored.append((ci, sim))
        scored.sort(key=lambda x: x[1], reverse=True)
        return [ci for ci, _ in scored[:self.nprobe]]


import threading as _threading

_fallback_indexes = _threading.local()


def vector_search(
    storage: StorageBackend,
    embedder: Embedder,
    query: str,
    user_id: str = "default",
    memory_type=None,
    limit: int = 20,
    threshold: float = 0.1,
    include_archived: bool = False,
) -> dict[str, float]:
    """Utility: vector search with IVF acceleration.

    Tries storage.search_by_vector() first (SQLiteBackend has this).
    Falls back to IVF-accelerated search for custom backends that
    only implement get_all_embeddings().

    The fallback IVF index is thread-local so concurrent users with
    custom backends don't overwrite each other's index.

    Returns {memory_id: similarity_score}.
    """
    query_embedding = embedder.embed(query)

    try:
        results = storage.search_by_vector(
            query_embedding,
            user_id=user_id,
            memory_type=memory_type,
            limit=limit,
            threshold=threshold,
            include_archived=include_archived,
        )
        return {mid: sim for mid, sim in results}
    except AttributeError:
        pass

    all_embeddings = storage.get_all_embeddings(
        user_id=user_id,
        memory_type=memory_type,
        include_archived=include_archived,
    )

    if not all_embeddings:
        return {}

    emb_dict = {mid: emb for mid, emb in all_embeddings}

    index = getattr(_fallback_indexes, "index", None)
    if index is None:
        index = IVFIndex()
        _fallback_indexes.index = index

    if index.needs_rebuild or not index._built:
        index.build(all_embeddings)

    results = index.search(
        query_embedding, emb_dict, limit=limit, threshold=threshold,
    )
    return {mid: sim for mid, sim in results}
