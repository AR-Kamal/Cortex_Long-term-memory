"""
Ripple Retrieval — The Core Innovation of Cortex

Standard RAG retrieval: query → embed → top-k similar vectors → done.

Ripple retrieval: query → embed → find seeds → activate associations →
  spread through graph → collect activated memories → rank by multiple
  signals → return rich, contextual results.

The metaphor is a stone dropped in water:
1. The stone (query) hits the surface → direct matches (seeds)
2. Ripples spread outward → associated memories activate
3. Waves reinforce where they overlap → convergent evidence
4. The final pattern captures both explicit and implicit relevance

This is why Cortex can recall "that time we talked about your dog"
when you mention "taking a walk" — because walking and dogs are
associated in the memory graph, even if the word "dog" never appeared
in the current query.
"""

from __future__ import annotations

import time

from ..types import (
    EmotionalState, Memory, MemoryType, RetrievalResult,
)
from ..protocols import Embedder, StorageBackend
from ..layers.episodic import EpisodicLayer
from ..layers.semantic import SemanticLayer
from ..layers.emotional import EmotionalLayer
from ..layers.identity import IdentityLayer
from ..layers.rapport import compute_memory_depth, RAPPORT_DEPTH_LIMITS
from ..layers.context_namespace import ContextNamespace
from ..graph.associations import AssociationGraph


class RippleRetriever:
    """Multi-signal memory retrieval with spreading activation.

    Combines:
    - Vector similarity (semantic relevance)
    - Keyword matching (exact term recall)
    - Association graph traversal (contextual connections)
    - Memory strength (importance and recency)
    - Emotional congruence (mood-appropriate recall)
    """

    def __init__(
        self,
        storage: StorageBackend,
        embedder: Embedder,
        episodic: EpisodicLayer,
        semantic: SemanticLayer,
        emotional: EmotionalLayer,
        graph: AssociationGraph,
        identity: IdentityLayer | None = None,
        context_ns: ContextNamespace | None = None,
        # Retrieval parameters
        max_results: int = 10,
        max_ripple_depth: int = 3,
        ripple_decay: float = 0.6,
        candidates_per_layer: int = 50,
        # Score weights
        w_relevance: float = 0.35,
        w_strength: float = 0.20,
        w_emotional: float = 0.20,
        w_association: float = 0.25,
    ) -> None:
        self.storage = storage
        self.embedder = embedder
        self.episodic = episodic
        self.semantic = semantic
        self.emotional = emotional
        self.graph = graph
        self.identity = identity
        self.context_ns = context_ns

        self.max_results = max_results
        self.max_ripple_depth = max_ripple_depth
        self.ripple_decay = ripple_decay
        self.candidates_per_layer = candidates_per_layer

        self.w_relevance = w_relevance
        self.w_strength = w_strength
        self.w_emotional = w_emotional
        self.w_association = w_association

    def recall(
        self,
        query: str,
        user_id: str = "default",
        current_emotion: EmotionalState | None = None,
        max_results: int | None = None,
        memory_types: list[MemoryType] | None = None,
        rapport_level: str | None = None,
        topic_boosts: dict[str, float] | None = None,
    ) -> list[RetrievalResult]:
        """The main retrieval method. This is what the AI companion calls.

        Steps:
        1. Find seed memories (direct matches from each layer)
        2. Ripple through the association graph
        3. Score all activated memories on multiple dimensions
        4. Apply habit-based topic boosts for time-of-day relevance
        5. Filter by rapport-appropriate disclosure depth
        6. Rank and return the top results

        Args:
            rapport_level: If provided ("new", "acquaintance", "familiar",
                "close"), memories with disclosure depth exceeding the
                rapport level's limit are filtered out. This prevents
                intimate memories from surfacing to new/low-rapport users.
            topic_boosts: Optional {topic_keyword: boost_weight} mapping from
                HabitTracker. Memories whose content matches boosted topics
                get a score bonus, making time-appropriate topics surface
                naturally. E.g., gaming memories boosted on weekend evenings.
        """
        max_results = max_results or self.max_results
        if memory_types is None:
            memory_types = [
                MemoryType.EPISODIC, MemoryType.SEMANTIC, MemoryType.EMOTIONAL,
            ]

        # Phase 1: Direct search across layers → seed candidates
        candidates: dict[str, RetrievalResult] = {}

        if MemoryType.EPISODIC in memory_types:
            episodic_results = self.episodic.search_by_content(
                query, user_id=user_id, limit=self.candidates_per_layer
            )
            for mem, score in episodic_results:
                candidates[mem.id] = RetrievalResult(
                    memory=mem,
                    relevance_score=score,
                    strength_score=mem.current_strength,
                    ripple_depth=0,
                )

        if MemoryType.SEMANTIC in memory_types:
            semantic_results = self.semantic.search(
                query, user_id=user_id, limit=self.candidates_per_layer
            )
            for mem, score in semantic_results:
                if mem.id in candidates:
                    candidates[mem.id].relevance_score = max(
                        candidates[mem.id].relevance_score, score
                    )
                else:
                    candidates[mem.id] = RetrievalResult(
                        memory=mem,
                        relevance_score=score,
                        strength_score=mem.current_strength,
                        ripple_depth=0,
                    )

        # Emotional memories: search by emotional similarity + content
        if MemoryType.EMOTIONAL in memory_types and current_emotion:
            emo_results = self.emotional.find_similar_moments(
                current_emotion, user_id=user_id, limit=self.candidates_per_layer
            )
            for mem, emo_sim in emo_results:
                if mem.id in candidates:
                    candidates[mem.id].emotional_score = max(
                        candidates[mem.id].emotional_score, emo_sim
                    )
                else:
                    candidates[mem.id] = RetrievalResult(
                        memory=mem,
                        relevance_score=0.1,  # Low base relevance
                        strength_score=mem.current_strength,
                        emotional_score=emo_sim,
                        ripple_depth=0,
                    )

        # Identity memories: always searched for personality consistency
        if self.identity and MemoryType.SEMANTIC in memory_types:
            identity_results = self.identity.search_identity(
                query, user_id=user_id, limit=10,
            )
            for mem, sim in identity_results:
                if mem.id in candidates:
                    candidates[mem.id].relevance_score = max(
                        candidates[mem.id].relevance_score, sim,
                    )
                else:
                    candidates[mem.id] = RetrievalResult(
                        memory=mem,
                        relevance_score=sim,
                        strength_score=mem.current_strength,
                        ripple_depth=0,
                    )

        if not candidates:
            return []

        # Phase 2: Ripple through the association graph
        seed_ids = list(candidates.keys())
        activations, ripple_depths = self.graph.ripple(
            seed_ids=seed_ids,
            max_depth=self.max_ripple_depth,
            decay_factor=self.ripple_decay,
            max_total=self.candidates_per_layer * 2,
        )

        # Add ripple-discovered memories (batch-fetch new ones)
        new_ripple_ids = [
            mid for mid in activations
            if mid not in candidates
        ]
        ripple_batch = self.storage.get_memories_batch(new_ripple_ids)

        for mem_id, activation in activations.items():
            if mem_id in candidates:
                # Boost existing candidates with association support
                candidates[mem_id].association_score = activation
            else:
                mem = ripple_batch.get(mem_id)
                if mem and mem.user_id == user_id:
                    candidates[mem_id] = RetrievalResult(
                        memory=mem,
                        relevance_score=0.0,
                        strength_score=mem.current_strength,
                        association_score=activation,
                        ripple_depth=ripple_depths.get(mem_id, 0),
                    )

        # Phase 3: Emotional scoring
        # Use max() to preserve Phase 1 emotional scores (from find_similar_moments)
        # and cap at 1.0 to keep emotional signal proportional to other scores
        if current_emotion and current_emotion.intensity() > 0.1:
            mood_bias = self.emotional.compute_mood_bias(current_emotion)
            for result in candidates.values():
                mem_tone = result.memory.emotion.tone.value
                bias = mood_bias.get(mem_tone, 1.0)
                emo_sim = current_emotion.similarity(result.memory.emotion)
                phase3_score = min(1.0, emo_sim * bias)
                result.emotional_score = max(result.emotional_score, phase3_score)
        else:
            for result in candidates.values():
                baseline = result.memory.emotion.intensity() * 0.3
                result.emotional_score = max(result.emotional_score, baseline)

        # Phase 3b: Normalize relevance across the candidate set.
        # The absolute magnitude of a seed's relevance score is
        # embedder-dependent — the builtin spectral-hash embedder produces
        # cosine scores compressed into a low range (~0.05-0.3) even for
        # strong semantic matches, while a transformer spreads them 0-1.
        # Left un-normalized, the fixed w_relevance weight is swamped by
        # strength/association (which are already 0-1), so ranking collapses
        # to "by memory strength" instead of "by query relevance". Scaling
        # relevance by the best seed restores it as the dominant ranking
        # signal regardless of embedder, with no effect when it is already
        # well-scaled (the max simply maps to 1.0).
        max_relevance = max(
            (r.relevance_score for r in candidates.values()), default=0.0,
        )
        if max_relevance > 1e-9:
            for result in candidates.values():
                result.relevance_score = result.relevance_score / max_relevance

        # Phase 4: Compute final scores and rank
        for result in candidates.values():
            result.compute_final_score(
                w_relevance=self.w_relevance,
                w_strength=self.w_strength,
                w_emotional=self.w_emotional,
                w_association=self.w_association,
            )

        # Phase 4a: Habit-based topic boosts
        # If the user typically discusses certain topics at this time of day,
        # give matching memories a score bonus. Uses pre-stored tags instead
        # of re-extracting keywords from content.
        if topic_boosts:
            for result in candidates.values():
                mem_keywords = result.memory.tags
                best_boost = 0.0
                for topic, boost in topic_boosts.items():
                    if topic in mem_keywords:
                        best_boost = max(best_boost, boost)
                if best_boost > 0:
                    result.final_score *= (1.0 + best_boost * 0.3)

        # Phase 4b: Rapport-gated depth filtering
        # Filter out memories whose disclosure depth exceeds the allowed
        # limit for the current rapport level. This prevents intimate
        # memories from surfacing to low-rapport users who have history
        # from prior sessions. Skip for "new" users (no prior history to
        # protect) and "close" users (full access).
        if (rapport_level
                and rapport_level not in ("new", "close")
                and rapport_level in RAPPORT_DEPTH_LIMITS):
            max_depth = RAPPORT_DEPTH_LIMITS[rapport_level]
            candidates = {
                mid: r for mid, r in candidates.items()
                if compute_memory_depth(r.memory) <= max_depth
            }

        # Phase 4c: Filter superseded beliefs
        candidates = {
            mid: r for mid, r in candidates.items()
            if not r.memory.metadata.get("superseded")
        }

        ranked = sorted(
            candidates.values(),
            key=lambda r: r.final_score,
            reverse=True,
        )

        # Apply context namespace filtering (privacy + namespace separation)
        if self.context_ns:
            ranked = self.context_ns.filter_results(ranked)

        # Take top results
        top_results = ranked[:max_results]

        # Reinforce retrieved memories (they were accessed!).
        # Skip memories that were already reinforced within the last
        # 60 seconds to avoid redundant DB writes when recall() and
        # build_context() fire in the same request cycle.
        now = time.time()
        to_update = []
        for result in top_results:
            mem = result.memory
            if now - mem.last_accessed > 60:
                mem.reinforce()
                to_update.append(mem)
        if to_update:
            self.storage.update_memories_batch(to_update)

        # Reinforce the association paths between co-retrieved memories
        if len(top_results) >= 2:
            path_ids = [r.memory.id for r in top_results[:5]]
            self.graph.reinforce_path(path_ids)

        return top_results

    def format_results_as_context(
        self,
        results: list[RetrievalResult],
        max_tokens: int = 2000,
    ) -> str:
        """Format retrieval results as context text for an LLM prompt.

        Builds incrementally within the token budget — stops adding
        entries when the budget is exhausted instead of building
        everything then truncating.
        """
        if not results:
            return ""

        max_chars = max_tokens * 4
        parts = ["[Relevant memories:]"]
        total_chars = len(parts[0])

        semantic_results = [r for r in results if r.memory.memory_type == MemoryType.SEMANTIC]
        episodic_results = [r for r in results if r.memory.memory_type == MemoryType.EPISODIC]
        emotional_results = [r for r in results if r.memory.memory_type == MemoryType.EMOTIONAL]

        for header, group, max_content_len in [
            ("\n[Known facts:]", semantic_results, 0),
            ("\n[Past conversations:]", episodic_results, 200),
            ("\n[Emotional context:]", emotional_results, 100),
        ]:
            if not group:
                continue
            if total_chars + len(header) + 2 > max_chars:
                continue
            parts.append(header)
            total_chars += len(header) + 1
            for r in group:
                content = r.memory.summary or r.memory.content
                if max_content_len:
                    content = content[:max_content_len]
                line = f"- {content}"
                if total_chars + len(line) + 1 > max_chars:
                    break
                parts.append(line)
                total_chars += len(line) + 1

        return "\n".join(parts)

