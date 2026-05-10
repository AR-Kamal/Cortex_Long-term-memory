"""
Memory Consolidation Pipeline

Inspired by how the human brain consolidates memories during sleep.
During waking hours, the hippocampus rapidly encodes episodic memories.
During sleep, these are "replayed" and the important patterns are
transferred to neocortical semantic memory.

Cortex's consolidation does the same thing:
1. Cluster similar episodic memories
2. Extract common facts/patterns from clusters
3. Create semantic memories from these extracted facts
4. Strengthen important associations
5. Let weak memories decay

This runs periodically (not in real-time) to avoid slowing down
the main conversation loop.
"""

from __future__ import annotations

import re as _re
import time
from collections import defaultdict
from typing import TYPE_CHECKING

from ..types import Memory, MemoryType, Association, AssociationType
from ..protocols import Embedder, StorageBackend
from ..layers.semantic import SemanticLayer
from ..utils.text import extract_keywords, compress_text

if TYPE_CHECKING:
    from ..layers.identity import IdentityLayer
    from ..layers.relationship import RelationshipTracker


class MemoryConsolidator:
    """Consolidates episodic memories into semantic knowledge."""

    def __init__(
        self,
        storage: StorageBackend,
        embedder: Embedder,
        semantic_layer: SemanticLayer,
        similarity_threshold: float = 0.5,
        min_cluster_size: int = 3,
        max_cluster_size: int = 20,
        relationship_tracker: RelationshipTracker | None = None,
        identity_layer: IdentityLayer | None = None,
    ) -> None:
        self.storage = storage
        self.embedder = embedder
        self.semantic = semantic_layer
        self.similarity_threshold = similarity_threshold
        self.min_cluster_size = min_cluster_size
        self.max_cluster_size = max_cluster_size
        self.relationships = relationship_tracker
        self.identity = identity_layer
        self._last_consolidation: float = 0

    def consolidate(self, user_id: str = "default") -> dict[str, int]:
        """Run the full consolidation pipeline.

        Returns stats about what was consolidated.
        """
        stats = {
            "episodes_processed": 0,
            "clusters_found": 0,
            "facts_extracted": 0,
            "identity_traits_updated": 0,
            "relationship_facts_added": 0,
            "duplicates_removed": 0,
            "weak_memories_pruned": 0,
        }

        # Step 1: Get unconsolidated episodic memories
        all_episodes = self.storage.get_memories_by_type(
            MemoryType.EPISODIC, user_id=user_id, limit=500
        )
        episodes = [e for e in all_episodes if not e.metadata.get("consolidated")]
        stats["episodes_processed"] = len(episodes)

        if len(episodes) < self.min_cluster_size:
            self._last_consolidation = time.time()
            return stats

        # Step 2: Cluster similar episodes
        clusters = self._cluster_memories(episodes)
        stats["clusters_found"] = len(clusters)

        # Step 3: Extract facts from clusters large enough to be meaningful
        for cluster in clusters:
            if len(cluster) >= self.min_cluster_size:
                facts = self._extract_facts(cluster)
                for fact, category, strength in facts:
                    self.semantic.store_fact(
                        fact=fact,
                        category=category,
                        user_id=user_id,
                        base_strength=strength,
                    )
                    stats["facts_extracted"] += 1

                    # Feed extracted facts back into identity/relationship layers
                    self._feed_back(fact, category, user_id, stats)

        # Mark ALL processed episodes as consolidated — even those that
        # didn't form large clusters. Re-processing unique episodes on
        # future runs won't produce different results.
        now = time.time()
        for episode in episodes:
            episode.metadata["consolidated"] = True
            episode.metadata["consolidated_at"] = now
            self.storage.update_memory(episode)

        # Step 4: Deduplicate semantic memories
        stats["duplicates_removed"] = self.semantic.deduplicate(user_id=user_id)

        # Step 5: Prune weak memories
        stats["weak_memories_pruned"] = self.storage.prune_dead_memories()

        # Step 6: Prune weak associations
        self.storage.delete_weak_associations(min_strength=0.05)

        self._last_consolidation = time.time()
        return stats

    def _cluster_memories(self, memories: list[Memory]) -> list[list[Memory]]:
        """Cluster memories by semantic similarity.

        Uses a simple greedy clustering approach that's fast enough
        to run on hundreds of memories in milliseconds.
        """
        if not memories:
            return []

        # Filter to memories with embeddings
        with_embeddings = [m for m in memories if m.embedding]
        if not with_embeddings:
            return []

        # Greedy clustering: assign each memory to the nearest cluster
        # or start a new cluster if nothing is close enough
        clusters: list[list[Memory]] = []
        centroids: list[list[float]] = []

        for mem in with_embeddings:
            best_cluster = -1
            best_sim = self.similarity_threshold

            for i, centroid in enumerate(centroids):
                sim = self.embedder.similarity(mem.embedding, centroid)
                if sim > best_sim and len(clusters[i]) < self.max_cluster_size:
                    best_sim = sim
                    best_cluster = i

            if best_cluster >= 0:
                clusters[best_cluster].append(mem)
                # Update centroid (running average)
                centroids[best_cluster] = self._average_vectors(
                    [m.embedding for m in clusters[best_cluster]]
                )
            else:
                clusters.append([mem])
                centroids.append(mem.embedding[:])

        return clusters

    def _extract_facts(
        self, cluster: list[Memory]
    ) -> list[tuple[str, str, float]]:
        """Extract factual statements from a cluster of related episodes.

        Returns list of (fact_text, category, strength) tuples.

        This is a heuristic extraction — for production use with an LLM,
        you'd send the cluster to the LLM for summarization. Here we use
        keyword analysis and pattern detection.
        """
        facts = []

        # Collect all content
        all_content = " ".join(m.content for m in cluster)
        all_keywords = extract_keywords(all_content, top_k=15)

        # Identify recurring themes across the cluster
        keyword_frequency: dict[str, int] = defaultdict(int)
        for mem in cluster:
            mem_keywords = set(extract_keywords(mem.content, top_k=10))
            for kw in mem_keywords:
                keyword_frequency[kw] += 1

        # Keywords that appear in multiple episodes are likely important facts
        recurring = {
            kw: count for kw, count in keyword_frequency.items()
            if count >= max(2, len(cluster) // 3)
        }

        if recurring:
            # Create a consolidated summary fact
            summary = compress_text(all_content, max_length=200)
            top_keywords = sorted(recurring, key=recurring.get, reverse=True)[:5]
            category = top_keywords[0] if top_keywords else "general"

            # Strength based on how many episodes contributed
            strength = min(0.9, 0.5 + 0.05 * len(cluster))

            facts.append((summary, category, strength))

        # Look for personal information patterns
        personal_facts = self._extract_personal_info(cluster)
        facts.extend(personal_facts)

        return facts

    def _extract_personal_info(
        self, cluster: list[Memory]
    ) -> list[tuple[str, str, float]]:
        """Extract personal information patterns from episodes.

        Looks for patterns like:
        - "my name is X" → identity fact
        - "I like/love X" → preference fact
        - "I work at X" → identity fact
        - "my dog/cat/pet X" → personal fact
        """
        facts = []
        all_text = " ".join(m.content.lower() for m in cluster)

        # Pattern-based extraction (simple but effective)
        import re

        patterns = [
            (r"my name is (\w+)", "identity", 0.9),
            (r"i(?:'m| am) (\w[\w\s]{1,30}?)(?:[.,!?]|$)", "identity", 0.6),
            (r"i (?:really )?(?:love|like|enjoy|adore) (\w[\w\s]{1,30})", "preferences", 0.7),
            (r"i (?:hate|dislike|can't stand) (\w[\w\s]{1,30})", "preferences", 0.7),
            (r"my favorite (\w[\w\s]{1,30})", "preferences", 0.8),
            (r"i work (?:at|for|in) (\w[\w\s]{1,30})", "identity", 0.8),
            (r"i live in (\w[\w\s]{1,30})", "identity", 0.8),
            (r"my (?:dog|cat|pet)(?:'s| is| named) (\w+)", "personal", 0.8),
            (r"i(?:'m| am) (\d+) years old", "identity", 0.8),
            (r"my birthday is (.{5,20})", "identity", 0.9),
        ]

        for pattern, category, strength in patterns:
            matches = re.findall(pattern, all_text)
            for match in matches:
                fact_text = f"{pattern.split('(')[0].replace('\\', '').strip()} {match}".strip()
                # Clean up the fact text
                fact_text = re.sub(r'[?+*\\]', '', fact_text)
                if len(fact_text) > 10:
                    facts.append((fact_text, category, strength))

        return facts

    def _feed_back(
        self, fact: str, category: str, user_id: str, stats: dict,
    ) -> None:
        """Feed an extracted fact back into identity and relationship layers.

        Closes the consolidation loop: episodic → semantic → identity/relationships.
        """
        # Feed identity-category facts to the identity layer
        if self.identity and category == "identity":
            trait = self._parse_identity_trait(fact)
            if trait:
                name, value = trait
                # Only set if not already known (don't overwrite explicit traits)
                existing = self.identity.get_trait(name, user_id=user_id)
                if existing is None:
                    self.identity.set_trait(
                        name, value, category="identity", user_id=user_id,
                    )
                    stats["identity_traits_updated"] += 1

        # Feed facts that mention known people to the relationship tracker
        if self.relationships:
            all_people = self.relationships.get_all_people(user_id)
            fact_lower = fact.lower()
            for person in all_people:
                person_name = person.get("name", "")
                if person_name and person_name.lower() in fact_lower:
                    self.relationships.add_fact_about_person(
                        person_name, fact, user_id,
                    )
                    stats["relationship_facts_added"] += 1
                    break

    @staticmethod
    def _parse_identity_trait(fact: str) -> tuple[str, str] | None:
        """Try to extract a trait name/value pair from a consolidated fact."""
        patterns = [
            (_re.compile(r"my name is (\w+)", _re.I), "name"),
            (_re.compile(r"i work (?:at|for|in) (.+?)(?:[.,!?]|$)", _re.I), "workplace"),
            (_re.compile(r"i live in (.+?)(?:[.,!?]|$)", _re.I), "location"),
            (_re.compile(r"i(?:'m| am) (\d+) years old", _re.I), "age"),
            (_re.compile(r"my birthday is (.{5,20}?)(?:[.,!?]|$)", _re.I), "birthday"),
        ]
        for pattern, trait_name in patterns:
            match = pattern.search(fact)
            if match:
                value = match.group(1).strip()
                if value:
                    return (trait_name, value)
        return None

    def _average_vectors(self, vectors: list[list[float]]) -> list[float]:
        """Compute the centroid of a list of vectors."""
        if not vectors:
            return []
        dim = len(vectors[0])
        result = [0.0] * dim
        for vec in vectors:
            for i in range(dim):
                result[i] += vec[i]
        n = len(vectors)
        return [v / n for v in result]

    def should_consolidate(self, interval_hours: float = 1.0) -> bool:
        """Check if enough time has passed since last consolidation."""
        elapsed = time.time() - self._last_consolidation
        return elapsed > interval_hours * 3600
