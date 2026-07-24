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

from ..layers.semantic import SemanticLayer
from ..protocols import Embedder, LLMProvider, StorageBackend
from ..types import AssociationType, Memory, MemoryType
from ..utils.ambient import is_ambient_memory
from ..utils.text import compress_text, extract_keywords
from .llm_extract import extract_facts_with_llm

_ASSOC_DECAY_RATES = {
    AssociationType.TEMPORAL: 0.85,
    AssociationType.EMOTIONAL: 0.92,
    AssociationType.CAUSAL: 0.97,
    AssociationType.THEMATIC: 0.96,
    AssociationType.IDENTITY: 1.0,
    AssociationType.CONTRAST: 0.95,
}

if TYPE_CHECKING:
    from ..layers.identity import IdentityLayer
    from ..layers.relationship import RelationshipTracker


_PERSONAL_INFO_PATTERNS = [
    (_re.compile(r"my name is (\w+)", _re.I), "identity", 0.9, "my name is"),
    (_re.compile(r"i(?:'m| am) (\w[\w\s]{1,30}?)(?:[.,!?]|$)", _re.I), "identity", 0.6, "i am"),
    (_re.compile(r"i (?:really )?(?:love|like|enjoy|adore) (\w[\w\s]{1,30})", _re.I), "preferences", 0.7, "i love"),
    (_re.compile(r"i (?:hate|dislike|can't stand) (\w[\w\s]{1,30})", _re.I), "preferences", 0.7, "i hate"),
    (_re.compile(r"my favorite (\w[\w\s]{1,30})", _re.I), "preferences", 0.8, "my favorite"),
    (_re.compile(r"i work (?:at|for|in) (\w[\w\s]{1,30})", _re.I), "identity", 0.8, "i work at"),
    (_re.compile(r"i live in (\w[\w\s]{1,30})", _re.I), "identity", 0.8, "i live in"),
    (_re.compile(r"my (?:dog|cat|pet)(?:'s| is| named) (\w+)", _re.I), "personal", 0.8, "my pet named"),
    (_re.compile(r"i(?:'m| am) (\d+) years old", _re.I), "identity", 0.8, "i am"),
    (_re.compile(r"my birthday is (.{5,20})", _re.I), "identity", 0.9, "my birthday is"),
]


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
        min_prune_strength: float = 0.01,
        ner=None,
        llm: LLMProvider | None = None,
        llm_max_cluster_chars: int = 8000,
    ) -> None:
        self.storage = storage
        self.embedder = embedder
        self.semantic = semantic_layer
        self.similarity_threshold = similarity_threshold
        self.min_cluster_size = min_cluster_size
        self.max_cluster_size = max_cluster_size
        self.relationships = relationship_tracker
        self.identity = identity_layer
        self.min_prune_strength = min_prune_strength
        self._ner = ner
        self._llm = llm
        self._llm_max_cluster_chars = llm_max_cluster_chars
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
        now_ts = time.time()
        review_cooldown = 86400  # 24 hours before reconsidering unclustered episodes
        episodes = [
            e for e in all_episodes
            if not e.metadata.get("consolidated")
            and not is_ambient_memory(e)
            and (now_ts - e.metadata.get("reviewed_at", 0)) > review_cooldown
        ]
        stats["episodes_processed"] = len(episodes)

        if len(episodes) < self.min_cluster_size:
            self._last_consolidation = time.time()
            return stats

        # Step 2: Cluster similar episodes
        clusters = self._cluster_memories(episodes)
        stats["clusters_found"] = len(clusters)

        # Pre-fetch people list once for the entire consolidation run
        known_people = (
            self.relationships.get_all_people(user_id)
            if self.relationships else []
        )

        # Step 3: Extract facts from clusters and mark each cluster immediately.
        # Per-cluster marking is crash-safe: if consolidation fails mid-way,
        # already-processed clusters won't be re-processed on retry.
        consolidated_ids: set[str] = set()
        for cluster in clusters:
            if len(cluster) >= self.min_cluster_size:
                facts = self._extract_facts(cluster)

                # Batch-embed all fact texts before sequential storage
                fact_texts = [fact for fact, _, _ in facts]
                embeddings = self.semantic.pre_embed_batch(fact_texts)

                for (fact, category, strength), emb in zip(facts, embeddings):
                    self.semantic.store_fact(
                        fact=fact,
                        category=category,
                        user_id=user_id,
                        base_strength=strength,
                        embedding=emb,
                    )
                    stats["facts_extracted"] += 1

                    # Feed extracted facts back into identity/relationship layers
                    self._feed_back(fact, category, user_id, stats, known_people)

                now = time.time()
                for episode in cluster:
                    episode.metadata["consolidated"] = True
                    episode.metadata["consolidated_at"] = now
                    episode.base_strength = max(0.1, episode.base_strength * 0.5)
                    consolidated_ids.add(episode.id)
                self.storage.update_memories_batch(cluster)
            else:
                # Small cluster — use reviewed_at cooldown so these episodes
                # are reconsidered when more related episodes arrive
                now = time.time()
                for episode in cluster:
                    episode.metadata["reviewed_at"] = now
                self.storage.update_memories_batch(cluster)

        # Mark unclustered episodes with a review timestamp
        clustered_ids = {m.id for c in clusters for m in c}
        unclustered = []
        now = time.time()
        for episode in episodes:
            if episode.id not in clustered_ids:
                episode.metadata["reviewed_at"] = now
                unclustered.append(episode)
        if unclustered:
            self.storage.update_memories_batch(unclustered)

        # Step 4: Deduplicate semantic memories
        stats["duplicates_removed"] = self.semantic.deduplicate(user_id=user_id)

        # Step 5: Prune weak memories
        stats["weak_memories_pruned"] = self.storage.prune_dead_memories(
            min_strength=self.min_prune_strength, user_id=user_id,
        )

        # Step 6: Decay associations — skip if already decayed this run.
        # Track last decay timestamp so a crash mid-consolidation won't
        # double-decay on retry.
        decay_state = self.storage.load_component_state("assoc_decay") or {}
        last_decay = decay_state.get("last_decay_at", 0)
        if time.time() - last_decay > 300:
            decay_rates = {at.name: rate for at, rate in _ASSOC_DECAY_RATES.items()}
            if hasattr(self.storage, "decay_associations_by_type"):
                self.storage.decay_associations_by_type(decay_rates, user_id)
            else:
                all_assocs = self.storage.get_all_associations_for_user(user_id)
                if all_assocs:
                    for assoc in all_assocs:
                        rate = _ASSOC_DECAY_RATES.get(assoc.association_type, 0.95)
                        assoc.strength *= rate
                    self.storage.update_associations_batch(all_assocs)
            self.storage.delete_weak_associations(min_strength=0.05, user_id=user_id)
            self.storage.save_component_state(
                "assoc_decay", {"last_decay_at": time.time()},
            )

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
        cluster_counts: list[int] = []

        for mem in with_embeddings:
            best_cluster = -1
            best_sim = self.similarity_threshold

            for i, centroid in enumerate(centroids):
                sim = self.embedder.similarity(mem.embedding, centroid)
                if sim > best_sim and cluster_counts[i] < self.max_cluster_size:
                    best_sim = sim
                    best_cluster = i

            if best_cluster >= 0:
                clusters[best_cluster].append(mem)
                # Incremental centroid update: O(d) instead of O(n*d)
                # Re-normalize so dot-product similarity stays accurate
                n = cluster_counts[best_cluster]
                avg = [
                    (c * n + e) / (n + 1)
                    for c, e in zip(centroids[best_cluster], mem.embedding)
                ]
                mag = sum(v * v for v in avg) ** 0.5
                centroids[best_cluster] = (
                    [v / mag for v in avg] if mag > 1e-10 else avg
                )
                cluster_counts[best_cluster] = n + 1
            else:
                clusters.append([mem])
                centroids.append(mem.embedding[:])
                cluster_counts.append(1)

        return clusters

    def _extract_facts(
        self, cluster: list[Memory]
    ) -> list[tuple[str, str, float]]:
        """Extract factual statements from a cluster of related episodes.

        Returns list of (fact_text, category, strength) tuples.

        When an LLM provider is available, uses it for high-quality extraction.
        Falls back to keyword heuristics if the LLM is unavailable or fails.
        """
        if self._llm is not None:
            llm_facts = extract_facts_with_llm(
                self._llm, cluster, max_cluster_chars=self._llm_max_cluster_chars,
            )
            if llm_facts is not None:
                personal_facts = self._extract_personal_info(cluster)
                seen = {f[0].lower() for f in llm_facts}
                for pf in personal_facts:
                    if pf[0].lower() not in seen:
                        llm_facts.append(pf)
                return llm_facts

        return self._extract_facts_heuristic(cluster)

    def _extract_facts_heuristic(
        self, cluster: list[Memory]
    ) -> list[tuple[str, str, float]]:
        """Keyword-frequency heuristic fallback for fact extraction."""
        facts = []

        all_content = " ".join(m.content for m in cluster)

        keyword_frequency: dict[str, int] = defaultdict(int)
        for mem in cluster:
            mem_keywords = set(extract_keywords(mem.content, top_k=10))
            for kw in mem_keywords:
                keyword_frequency[kw] += 1

        recurring = {
            kw: count for kw, count in keyword_frequency.items()
            if count >= max(2, len(cluster) // 3)
        }

        if recurring:
            summary = compress_text(all_content, max_length=200)
            top_keywords = sorted(recurring, key=lambda k: recurring[k], reverse=True)[:5]
            category = top_keywords[0] if top_keywords else "general"
            strength = min(0.9, 0.5 + 0.05 * len(cluster))
            facts.append((summary, category, strength))

        personal_facts = self._extract_personal_info(cluster)
        facts.extend(personal_facts)

        return facts

    def _extract_personal_info(
        self, cluster: list[Memory]
    ) -> list[tuple[str, str, float]]:
        """Extract personal information patterns from episodes.

        Uses regex patterns as the baseline. When NER is available,
        supplements with spaCy entity extraction to catch structured
        info the regexes miss (e.g. multi-word org names, locations
        that aren't in the regex templates).

        Deduplicates matches that appear multiple times across cluster episodes.
        """
        seen: set[str] = set()
        facts = []
        all_text = " ".join(m.content.lower() for m in cluster)

        # Regex-based extraction (always runs)
        for pattern, category, strength, prefix in _PERSONAL_INFO_PATTERNS:
            matches = pattern.findall(all_text)
            for match in matches:
                fact_text = f"{prefix} {match}".strip()
                if len(fact_text) > 10 and fact_text not in seen:
                    seen.add(fact_text)
                    facts.append((fact_text, category, strength))

        # NER-based extraction (supplements regex when available)
        if self._ner is not None:
            all_text_original = " ".join(m.content for m in cluster)
            ner_facts = self._ner.extract_personal_info(all_text_original)
            for fact_text, category, strength in ner_facts:
                fact_lower = fact_text.lower()
                if fact_lower not in seen and len(fact_text) > 10:
                    seen.add(fact_lower)
                    facts.append((fact_text, category, strength))

        return facts

    def _feed_back(
        self, fact: str, category: str, user_id: str, stats: dict,
        known_people: list[dict] | None = None,
    ) -> None:
        """Feed an extracted fact back into identity and relationship layers.

        Closes the consolidation loop: episodic → semantic → identity/relationships.
        Accepts a pre-fetched known_people list to avoid redundant DB queries.
        """
        # Feed identity-category facts to the identity layer
        if self.identity and category == "identity":
            trait = self._parse_identity_trait(fact)
            if trait:
                name, value = trait
                existing = self.identity.get_trait(name, user_id=user_id)
                if existing is None:
                    self.identity.set_trait(
                        name, value, category="identity", user_id=user_id,
                    )
                    stats["identity_traits_updated"] += 1

        # Feed facts that mention known people to the relationship tracker
        if self.relationships and known_people:
            fact_lower = fact.lower()
            for person in known_people:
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

    def should_consolidate(self, interval_hours: float = 1.0) -> bool:
        """Check if enough time has passed since last consolidation."""
        elapsed = time.time() - self._last_consolidation
        return elapsed > interval_hours * 3600
