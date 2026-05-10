"""
Semantic Memory Layer

Stores distilled facts and knowledge — the "what I know" memories.
In the brain, this is neocortex-dependent long-term memory.

Unlike episodic memories (specific events), semantic memories are:
- Context-free facts extracted from multiple episodes
- More durable (slower decay)
- Organized by topic/category
- The result of memory consolidation

For an entertainment AI, semantic memories are things like:
"User's name is Alex"
"User has a golden retriever named Max"
"User's favorite movie genre is sci-fi"
"User gets annoyed when I'm too formal"

Belief Revision:
When a new fact contradicts an existing one ("I love cats" vs
"Actually I'm a dog person now"), the old fact is superseded —
not deleted (we keep the history) but marked so only the latest
belief is used in recall.
"""

from __future__ import annotations

import time

from ..types import Memory, MemoryType
from ..protocols import Embedder, StorageBackend
from ..utils.text import extract_keywords, text_similarity_quick as text_similarity


class SemanticLayer:
    """Manages semantic (fact/knowledge) memories.

    Semantic memories have slower decay and are searched differently
    from episodic memories — they're looked up by topic and keyword,
    not by time or emotional state.
    """

    def __init__(self, storage: StorageBackend, embedder: Embedder) -> None:
        self.storage = storage
        self.embedder = embedder

    def store(self, memory: Memory) -> Memory:
        """Store a semantic memory (fact/knowledge).

        Semantic memories get lower decay rates and are strongly
        keyword-indexed for fast lookup.
        """
        memory.memory_type = MemoryType.SEMANTIC
        memory.decay_rate = 0.01  # Very slow decay — facts persist

        if not memory.embedding:
            text = memory.summary or memory.content
            memory.embedding = self.embedder.embed(text)
            self.embedder.update_idf(text)

        keywords = extract_keywords(memory.content, top_k=20)
        self.storage.store_memory(memory, keywords=keywords)
        return memory

    def store_fact(
        self,
        fact: str,
        category: str = "",
        user_id: str = "default",
        tags: set[str] | None = None,
        base_strength: float = 0.7,
    ) -> Memory:
        """Store a fact with automatic contradiction detection.

        If this fact contradicts an existing fact in the same category,
        the old fact is superseded (marked, not deleted) and this fact
        becomes the current belief.

        Usage:
            semantic.store_fact("User's name is Alex", category="identity")
            semantic.store_fact("Favorite color is blue", category="preferences")
            # Later:
            semantic.store_fact("Favorite color is green", category="preferences")
            # → "blue" fact is superseded, "green" is current
        """
        memory = Memory(
            content=fact,
            summary=fact,
            memory_type=MemoryType.SEMANTIC,
            user_id=user_id,
            base_strength=base_strength,
            decay_rate=0.01,
            tags=tags or set(),
        )
        if category:
            memory.tags.add(category)
            memory.metadata["category"] = category

        # Check for contradictions with existing facts
        superseded = self._detect_and_supersede(
            new_fact=fact, category=category, user_id=user_id, new_memory_id=memory.id,
        )
        if superseded:
            memory.metadata["supersedes"] = [m.id for m in superseded]

        return self.store(memory)

    def _detect_and_supersede(
        self,
        new_fact: str,
        category: str,
        user_id: str,
        new_memory_id: str,
    ) -> list[Memory]:
        """Detect if a new fact contradicts existing facts.

        Two facts are considered contradictory when:
        1. They're in the SAME category (topic match)
        2. Their embeddings are similar (about the same subject)
        3. Their text content is different (different assertion)

        Example: "Favorite color is blue" and "Favorite color is green"
        → same category, high embedding similarity, different content

        Superseded facts are kept but marked — the revision history
        is preserved for transparency.
        """
        if not category:
            return []

        # Get existing facts in the same category
        existing = self.search_by_category(category, user_id=user_id, limit=50)
        if not existing:
            return []

        new_embedding = self.embedder.embed(new_fact)
        superseded = []

        for old_mem in existing:
            # Skip already-superseded facts
            if old_mem.metadata.get("superseded"):
                continue

            if not old_mem.embedding:
                continue

            # Check embedding similarity (are they about the same subject?)
            # Threshold is lower than normal because category match already
            # confirms topic overlap — we just need the embeddings to confirm
            # they're about the same specific subject within that category.
            emb_sim = self.embedder.similarity(new_embedding, old_mem.embedding)
            if emb_sim < 0.3:
                continue  # Different subjects entirely

            # Check text similarity (are they saying the same thing?)
            txt_sim = text_similarity(new_fact.lower(), old_mem.content.lower())

            # Similar subject + different wording = belief update
            # Very similar text = duplicate (handled by deduplication)
            if emb_sim > 0.3 and txt_sim < 0.8:
                # This is a belief update — supersede the old fact
                old_mem.metadata["superseded"] = True
                old_mem.metadata["superseded_by"] = new_memory_id
                old_mem.metadata["superseded_at"] = time.time()
                # Lower the old fact's strength so it sinks in retrieval
                old_mem.base_strength = max(0.1, old_mem.base_strength * 0.3)
                self.storage.update_memory(old_mem)
                superseded.append(old_mem)

        return superseded

    def get_belief_history(
        self, category: str, user_id: str = "default",
    ) -> list[dict]:
        """Get the revision history of beliefs in a category.

        Returns a chronological list of facts, showing what the AI
        believed and when beliefs changed.
        """
        all_facts = self.search_by_category(
            category, user_id=user_id, limit=100,
        )
        history = []
        for fact in sorted(all_facts, key=lambda m: m.created_at):
            entry = {
                "fact": fact.content,
                "created_at": fact.created_at,
                "superseded": fact.metadata.get("superseded", False),
                "superseded_at": fact.metadata.get("superseded_at"),
                "current": not fact.metadata.get("superseded", False),
            }
            history.append(entry)
        return history

    def search(
        self,
        query: str,
        user_id: str = "default",
        limit: int = 15,
    ) -> list[tuple[Memory, float]]:
        """Search semantic memories by content relevance."""
        query_embedding = self.embedder.embed(query)
        all_embeddings = self.storage.get_all_embeddings(
            user_id=user_id, memory_type=MemoryType.SEMANTIC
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

        # For semantic memories, keywords are more important (exact fact lookup)
        all_ids = set(vector_scores) | set(keyword_scores)
        fused: list[tuple[str, float]] = []
        for mid in all_ids:
            v_score = vector_scores.get(mid, 0.0)
            k_score = keyword_scores.get(mid, 0.0)
            fused_score = 0.45 * v_score + 0.55 * k_score
            fused.append((mid, fused_score))

        fused.sort(key=lambda x: x[1], reverse=True)

        results = []
        for mem_id, score in fused[:limit]:
            mem = self.storage.get_memory(mem_id)
            if mem and mem.memory_type == MemoryType.SEMANTIC:
                results.append((mem, score))

        return results

    def search_by_category(
        self, category: str, user_id: str = "default", limit: int = 20
    ) -> list[Memory]:
        """Get all semantic memories in a category."""
        all_semantic = self.storage.get_memories_by_type(
            MemoryType.SEMANTIC, user_id=user_id, limit=500
        )
        matching = [
            m for m in all_semantic
            if category in m.tags or m.metadata.get("category") == category
        ]
        return matching[:limit]

    def get_user_profile(self, user_id: str = "default") -> dict[str, list[str]]:
        """Build a structured user profile from semantic memories.

        Returns CURRENT facts organized by category.
        Superseded (contradicted) facts are excluded — only the
        latest belief in each category is shown.
        """
        all_facts = self.storage.get_memories_by_type(
            MemoryType.SEMANTIC, user_id=user_id, limit=500
        )

        profile: dict[str, list[str]] = {}
        for fact in all_facts:
            # Skip superseded beliefs — only show current
            if fact.metadata.get("superseded"):
                continue
            category = fact.metadata.get("category", "general")
            if category not in profile:
                profile[category] = []
            profile[category].append(fact.content)

        return profile

    def deduplicate(self, user_id: str = "default", threshold: float = 0.85) -> int:
        """Remove duplicate or near-duplicate semantic memories.

        When consolidation creates a fact that already exists,
        keep the stronger one and merge tags.
        """
        all_facts = self.storage.get_memories_by_type(
            MemoryType.SEMANTIC, user_id=user_id, limit=1000
        )

        to_delete = set()
        for i, mem_a in enumerate(all_facts):
            if mem_a.id in to_delete or not mem_a.embedding:
                continue
            for j in range(i + 1, len(all_facts)):
                mem_b = all_facts[j]
                if mem_b.id in to_delete or not mem_b.embedding:
                    continue

                sim = self.embedder.similarity(mem_a.embedding, mem_b.embedding)
                if sim > threshold:
                    # Keep the one with higher strength, absorb the other's tags
                    if mem_a.current_strength >= mem_b.current_strength:
                        mem_a.tags |= mem_b.tags
                        mem_a.access_count += mem_b.access_count
                        self.storage.update_memory(mem_a)
                        to_delete.add(mem_b.id)
                    else:
                        mem_b.tags |= mem_a.tags
                        mem_b.access_count += mem_a.access_count
                        self.storage.update_memory(mem_b)
                        to_delete.add(mem_a.id)
                        break

        for mid in to_delete:
            self.storage.delete_memory(mid)

        return len(to_delete)
