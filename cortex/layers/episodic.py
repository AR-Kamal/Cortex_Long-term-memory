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

from typing import Optional

from ..types import Memory, MemoryType, EmotionalState
from ..protocols import Embedder, StorageBackend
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
        # Vector search
        query_embedding = self.embedder.embed(query)
        all_embeddings = self.storage.get_all_embeddings(
            user_id=user_id, memory_type=MemoryType.EPISODIC
        )

        vector_scores: dict[str, float] = {}
        for mem_id, emb in all_embeddings:
            sim = self.embedder.similarity(query_embedding, emb)
            if sim > 0.1:
                vector_scores[mem_id] = sim

        # Keyword search
        keywords = extract_keywords(query, top_k=10)
        keyword_results = self.storage.search_by_keywords(
            keywords, user_id=user_id, limit=limit * 2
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

        # Load full memory objects for top results
        results = []
        for mem_id, score in fused[:limit]:
            mem = self.storage.get_memory(mem_id)
            if mem:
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
        return [m for m in memories if m.memory_type == MemoryType.EPISODIC]

    def search_by_emotion(
        self,
        target_emotion: EmotionalState,
        user_id: str = "default",
        limit: int = 10,
    ) -> list[tuple[Memory, float]]:
        """Find episodic memories with similar emotional states.

        Useful for empathy ("I remember you felt this way before")
        and mood-appropriate recall.
        """
        all_memories = self.storage.get_memories_by_type(
            MemoryType.EPISODIC, user_id=user_id, limit=200
        )

        scored = []
        for mem in all_memories:
            emo_sim = target_emotion.similarity(mem.emotion)
            if emo_sim > 0.3:
                scored.append((mem, emo_sim))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:limit]

    def get_session_episodes(
        self, session_id: str, user_id: str = "default"
    ) -> list[Memory]:
        """Get all episodes from a specific conversation session."""
        return self.storage.get_recent_memories(
            user_id=user_id, session_id=session_id, limit=200
        )
