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

from ..protocols import Embedder, StorageBackend
from ..retrieval.vector_index import vector_search
from ..types import Memory, MemoryType
from ..utils.ambient import is_ambient_memory
from ..utils.text import extract_keywords
from ..utils.text import text_similarity_quick as text_similarity

_INTERNAL_TAGS = frozenset({
    "__mood_snapshot__", "__calendar_event__", "__identity__", "__relationship__",
})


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
        keyword-indexed for fast lookup. Keywords are stored with
        importance weights so unique terms rank higher than common ones.
        """
        memory.memory_type = MemoryType.SEMANTIC
        memory.decay_rate = 0.01  # Very slow decay — facts persist

        if not memory.embedding:
            text = memory.summary or memory.content
            memory.embedding = self.embedder.embed(text)
            self.embedder.update_idf(text)

        keywords = extract_keywords(memory.content, top_k=20, with_weights=True)
        self.storage.store_memory(memory, keywords=keywords)
        return memory

    def pre_embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Batch-embed fact texts before sequential store_fact() calls.

        Returns embeddings in the same order as texts. The caller
        sets memory.embedding before calling store()/store_fact()
        so the per-item embed is skipped. Also updates IDF for each text.
        Falls back to sequential embed() if the embedder lacks embed_batch.
        """
        if not texts:
            return []

        if hasattr(self.embedder, "embed_batch"):
            vectors = self.embedder.embed_batch(texts)
        else:
            vectors = [self.embedder.embed(t) for t in texts]

        for text in texts:
            self.embedder.update_idf(text)

        return vectors

    def store_fact(
        self,
        fact: str,
        category: str = "",
        user_id: str = "default",
        tags: set[str] | None = None,
        base_strength: float = 0.7,
        embedding: list[float] | None = None,
    ) -> Memory:
        """Store a fact with automatic contradiction detection.

        If this fact contradicts an existing fact in the same category,
        the old fact is superseded (marked, not deleted) and this fact
        becomes the current belief.

        Args:
            embedding: Pre-computed embedding from pre_embed_batch().
                       Skips per-item embed() in both store() and
                       _detect_and_supersede() when provided.
        """
        memory = Memory(
            content=fact,
            summary=fact,
            memory_type=MemoryType.SEMANTIC,
            user_id=user_id,
            base_strength=base_strength,
            decay_rate=0.01,
            tags=tags or set(),
            embedding=embedding,
        )
        if category:
            memory.tags.add(category)
            memory.metadata["category"] = category

        # Check for contradictions with existing facts
        superseded = self._detect_and_supersede(
            new_fact=fact, category=category, user_id=user_id,
            new_memory_id=memory.id, embedding=embedding,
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
        embedding: list[float] | None = None,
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

        new_embedding = embedding or self.embedder.embed(new_fact)
        superseded: list[Memory] = []

        for old_mem in existing:
            if old_mem.metadata.get("superseded"):
                continue

            if not old_mem.embedding:
                continue

            emb_sim = self.embedder.similarity(new_embedding, old_mem.embedding)
            if emb_sim < 0.7:
                continue

            txt_sim = text_similarity(new_fact.lower(), old_mem.content.lower())

            # High embedding similarity + different text = same subject, different claim
            if txt_sim < 0.8:
                old_mem.metadata["superseded"] = True
                old_mem.metadata["superseded_by"] = new_memory_id
                old_mem.metadata["superseded_at"] = time.time()
                old_mem.base_strength = max(0.1, old_mem.base_strength * 0.3)
                superseded.append(old_mem)

        if superseded:
            self.storage.update_memories_batch(superseded)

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
        # Seed by RANK (top-K most similar), not by an absolute cosine floor —
        # see EpisodicLayer.search_by_content for the rationale. A 0.1 floor
        # discards the builtin embedder's (compressed) true semantic matches.
        vector_scores = vector_search(
            self.storage, self.embedder, query,
            user_id=user_id, memory_type=MemoryType.SEMANTIC,
            limit=limit * 3, threshold=0.01,
        )

        # Keyword search (type-filtered to avoid cross-contamination)
        keywords = extract_keywords(query, top_k=10)
        keyword_results = self.storage.search_by_keywords(
            keywords, user_id=user_id, limit=limit * 2,
            memory_type=MemoryType.SEMANTIC,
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

    def search_by_category(
        self, category: str, user_id: str = "default", limit: int = 20
    ) -> list[Memory]:
        """Get all semantic memories in a category."""
        if hasattr(self.storage, "search_by_tags"):
            candidates = self.storage.search_by_tags(
                [category], user_id=user_id, limit=limit * 2,
            )
        else:
            candidates = [
                mem for mem, _score in self.storage.search_by_keywords(
                    [category], user_id=user_id, limit=limit * 3,
                )
            ]
        return [
            mem for mem in candidates
            if (not is_ambient_memory(mem)
                and mem.memory_type == MemoryType.SEMANTIC
                and (category in mem.tags
                     or mem.metadata.get("category") == category))
        ][:limit]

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
            if is_ambient_memory(fact):
                continue
            if fact.metadata.get("superseded"):
                continue
            if fact.tags & _INTERNAL_TAGS:
                continue
            if fact.metadata.get("relationship_entry"):
                continue
            category = fact.metadata.get("category", "general")
            if category not in profile:
                profile[category] = []
            profile[category].append(fact.content)

        return profile

    def deduplicate(self, user_id: str = "default", threshold: float = 0.85) -> int:
        """Remove duplicate or near-duplicate semantic memories.

        When consolidation creates a fact that already exists,
        keep the stronger one and merge tags. Pre-groups by category
        so facts in different categories skip the O(n^2) comparison.
        """
        all_semantic = self.storage.get_memories_by_type(
            MemoryType.SEMANTIC, user_id=user_id, limit=1000
        )
        all_facts = [
            m for m in all_semantic
            if (not is_ambient_memory(m)
                and not (m.tags & _INTERNAL_TAGS)
                and not m.metadata.get("identity"))
        ]

        # Group by category — duplicates can only exist within the same category
        from collections import defaultdict
        by_category: dict[str, list[Memory]] = defaultdict(list)
        for m in all_facts:
            cat = m.metadata.get("category", "general")
            by_category[cat].append(m)

        to_delete: set[str] = set()
        to_update: dict[str, Memory] = {}
        redirect_map: dict[str, str] = {}

        for group in by_category.values():
            for i, mem_a in enumerate(group):
                if mem_a.id in to_delete or not mem_a.embedding:
                    continue
                for j in range(i + 1, len(group)):
                    mem_b = group[j]
                    if mem_b.id in to_delete or not mem_b.embedding:
                        continue

                    sim = self.embedder.similarity(mem_a.embedding, mem_b.embedding)
                    if sim > threshold:
                        if mem_a.current_strength >= mem_b.current_strength:
                            mem_a.tags |= mem_b.tags
                            mem_a.access_count += mem_b.access_count
                            to_update[mem_a.id] = mem_a
                            to_delete.add(mem_b.id)
                            redirect_map[mem_b.id] = mem_a.id
                        else:
                            mem_b.tags |= mem_a.tags
                            mem_b.access_count += mem_a.access_count
                            to_update[mem_b.id] = mem_b
                            to_delete.add(mem_a.id)
                            redirect_map[mem_a.id] = mem_b.id
                            break

        # Redirect associations from deleted memories to survivors
        # before cascade-delete destroys them
        for dead_id, survivor_id in redirect_map.items():
            assocs = self.storage.get_associations(dead_id)
            redirected = []
            for assoc in assocs:
                if assoc.source_id == dead_id:
                    assoc.source_id = survivor_id
                if assoc.target_id == dead_id:
                    assoc.target_id = survivor_id
                if assoc.source_id != assoc.target_id:
                    redirected.append(assoc)
            if redirected:
                self.storage.store_associations_batch(redirected)

        if to_update:
            self.storage.update_memories_batch(list(to_update.values()))
        if to_delete:
            self.storage.delete_memories_batch(list(to_delete))

        return len(to_delete)
