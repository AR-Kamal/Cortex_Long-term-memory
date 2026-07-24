"""
Episodic Memory Layer

Stores specific events and conversations — the "what happened" memories.
In the brain, this is hippocampus-dependent memory.

Episodic memories are:
- Tied to specific times and contexts
- Rich in detail but decay faster than semantic memories
- The raw material from which semantic memories are consolidated
- Retrieved by temporal proximity, emotional similarity, or content match

For an entertainment AI, episodic memories are things like:
"User told me about their dog Max on Tuesday"
"We played a word game and the user won 3 rounds"
"User was upset about their exam results"
"""

from __future__ import annotations

from ..protocols import Embedder, StorageBackend
from ..retrieval.vector_index import vector_search
from ..types import EmotionalState, Memory, MemoryType
from ..utils.ambient import is_ambient_memory
from ..utils.text import extract_keywords


class EpisodicLayer:
    """Manages episodic (event/conversation) memories."""

    def __init__(self, storage: StorageBackend, embedder: Embedder) -> None:
        self.storage = storage
        self.embedder = embedder

    def store(self, memory: Memory) -> Memory:
        """Store a new episodic memory.

        Embeds the content and indexes keywords for fast retrieval.
        """
        memory.memory_type = MemoryType.EPISODIC

        # Generate embedding
        if not memory.embedding:
            # Embed the summary if available (more focused), else full content
            text_to_embed = memory.summary or memory.content
            memory.embedding = self.embedder.embed(text_to_embed)
            self.embedder.update_idf(text_to_embed)

        # Extract keywords for inverted index
        keywords = extract_keywords(memory.content, top_k=15)

        self.storage.store_memory(memory, keywords=keywords)
        return memory

    def pre_embed_batch(self, memories: list[Memory]) -> None:
        """Batch-embed memories that lack embeddings.

        Call before a loop of store() calls. Each memory gets its
        embedding set in place so store() skips the per-item embed.
        Falls back to sequential embed() if the embedder lacks embed_batch.
        """
        to_embed: list[tuple[int, str]] = []
        for i, mem in enumerate(memories):
            if not mem.embedding:
                to_embed.append((i, mem.summary or mem.content))

        if not to_embed:
            return

        texts = [t for _, t in to_embed]

        if hasattr(self.embedder, "embed_batch"):
            vectors = self.embedder.embed_batch(texts)
        else:
            vectors = [self.embedder.embed(t) for t in texts]

        for (idx, text), vec in zip(to_embed, vectors):
            memories[idx].embedding = vec
            self.embedder.update_idf(text)

    def search_by_content(
        self,
        query: str,
        user_id: str = "default",
        limit: int = 20,
    ) -> list[tuple[Memory, float]]:
        """Search episodic memories by content similarity.

        Uses both vector similarity and keyword matching,
        then fuses the scores.
        """
        # Seed by RANK (top-K most similar), not by an absolute cosine floor.
        # The builtin spectral-hash embedder compresses even strong semantic
        # matches into ~0.05-0.3, so a 0.1 floor (tuned for transformer-scale
        # cosines) silently drops true matches before they can be ranked.
        # A tiny floor only filters orthogonal noise; `limit` does the gating.
        vector_scores = vector_search(
            self.storage, self.embedder, query,
            user_id=user_id, memory_type=MemoryType.EPISODIC,
            limit=limit * 3, threshold=0.01,
        )

        # Keyword search (type-filtered to avoid cross-contamination)
        keywords = extract_keywords(query, top_k=10)
        keyword_results = self.storage.search_by_keywords(
            keywords, user_id=user_id, limit=limit * 2,
            memory_type=MemoryType.EPISODIC,
        )
        keyword_scores = {mem.id: score for mem, score in keyword_results}

        # Fuse scores: 60% vector + 40% keyword
        all_ids = set(vector_scores) | set(keyword_scores)
        fused: list[tuple[str, float]] = []
        for mid in all_ids:
            v_score = vector_scores.get(mid, 0.0)
            k_score = keyword_scores.get(mid, 0.0)
            fused_score = 0.6 * v_score + 0.4 * k_score
            fused.append((mid, fused_score))

        fused.sort(key=lambda x: x[1], reverse=True)

        # Batch-fetch full memory objects for top results
        top_fused = fused[:limit]
        memories_batch = self.storage.get_memories_batch(
            [mid for mid, _ in top_fused],
        )
        results = []
        for mem_id, score in top_fused:
            mem = memories_batch.get(mem_id)
            if mem and not is_ambient_memory(mem):
                results.append((mem, score))

        return results

    def search_by_time(
        self,
        user_id: str = "default",
        session_id: str | None = None,
        limit: int = 20,
    ) -> list[Memory]:
        """Get most recent episodic memories."""
        memories = self.storage.get_recent_memories(
            user_id=user_id, limit=limit, session_id=session_id
        )
        return [
            m for m in memories
            if m.memory_type == MemoryType.EPISODIC and not is_ambient_memory(m)
        ]

    def search_by_emotion(
        self,
        target_emotion: EmotionalState,
        user_id: str = "default",
        limit: int = 10,
    ) -> list[tuple[Memory, float]]:
        """Find episodic memories with similar emotional states.

        Useful for empathy ("I remember you felt this way before")
        and mood-appropriate recall.
        Pre-filters by valence range when the storage backend supports it.
        """
        margin = 0.6
        valence_range = (target_emotion.valence - margin, target_emotion.valence + margin)
        if hasattr(self.storage, "get_emotional_memories_filtered"):
            all_memories = self.storage.get_emotional_memories_filtered(
                user_id=user_id,
                memory_type="EPISODIC",
                valence_range=valence_range,
                limit=200,
            )
        else:
            all_memories = self.storage.get_memories_by_type(
                MemoryType.EPISODIC, user_id=user_id, limit=200
            )

        scored = []
        for mem in all_memories:
            if is_ambient_memory(mem):
                continue
            emo_sim = target_emotion.similarity(mem.emotion)
            if emo_sim > 0.3:
                scored.append((mem, emo_sim))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:limit]

    def get_session_episodes(
        self, session_id: str, user_id: str = "default"
    ) -> list[Memory]:
        """Get all episodes from a specific conversation session."""
        return [
            memory for memory in self.storage.get_recent_memories(
                user_id=user_id, session_id=session_id, limit=200,
            )
            if not is_ambient_memory(memory)
        ]
