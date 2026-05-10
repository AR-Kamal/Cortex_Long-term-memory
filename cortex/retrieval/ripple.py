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
from typing import Optional

from ..types import (
    EmotionalState, Memory, MemoryType, RetrievalResult,
)
from ..protocols import Embedder, StorageBackend
from ..layers.episodic import EpisodicLayer
from ..layers.semantic import SemanticLayer
from ..layers.emotional import EmotionalLayer
from ..layers.rapport import compute_memory_depth, RAPPORT_DEPTH_LIMITS
from ..graph.associations import AssociationGraph
from ..utils.text import extract_keywords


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

        if not candidates:
            return []

        # Phase 2: Ripple through the association graph
        seed_ids = list(candidates.keys())
        activations = self.graph.ripple(
            seed_ids=seed_ids,
            max_depth=self.max_ripple_depth,
            decay_factor=self.ripple_decay,
            max_total=self.candidates_per_layer * 2,
        )

        # Add ripple-discovered memories
        for mem_id, activation in activations.items():
            if mem_id in candidates:
                # Boost existing candidates with association support
                candidates[mem_id].association_score = activation
            else:
                # New memory discovered via ripple
                mem = self.storage.get_memory(mem_id)
                if mem and mem.user_id == user_id:
                    candidates[mem_id] = RetrievalResult(
                        memory=mem,
                        relevance_score=0.0,
                        strength_score=mem.current_strength,
                        association_score=activation,
                        ripple_depth=self._compute_ripple_depth(
                            mem_id, seed_ids, activations
                        ),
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
        # give matching memories a score bonus. This makes the AI feel like
        # it "knows your rhythm" — gaming memories surface on weekend evenings,
        # work memories on weekday mornings, etc.
        if topic_boosts:
            for result in candidates.values():
                mem_keywords = set(extract_keywords(result.memory.content, top_k=10))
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

        ranked = sorted(
            candidates.values(),
            key=lambda r: r.final_score,
            reverse=True,
        )

        # Take top results
        top_results = ranked[:max_results]

        # Reinforce retrieved memories (they were accessed!)
        for result in top_results:
            result.memory.reinforce()
            self.storage.update_memory(result.memory)

        # Reinforce the association paths between co-retrieved memories
        if len(top_results) >= 2:
            path_ids = [r.memory.id for r in top_results[:5]]
            self.graph.reinforce_path(path_ids)

        return top_results

    def recall_for_context(
        self,
        query: str,
        user_id: str = "default",
        current_emotion: EmotionalState | None = None,
        max_tokens: int = 2000,
    ) -> str:
        """Retrieve memories formatted as context text for an LLM.

        This is the convenience method for injecting memory into a prompt.
        Returns a formatted string ready to be prepended to the AI's context.
        """
        results = self.recall(
            query=query,
            user_id=user_id,
            current_emotion=current_emotion,
            max_results=15,
        )

        if not results:
            return ""

        parts = ["[Relevant memories:]"]

        # Group by type for cleaner presentation
        semantic_results = [r for r in results if r.memory.memory_type == MemoryType.SEMANTIC]
        episodic_results = [r for r in results if r.memory.memory_type == MemoryType.EPISODIC]
        emotional_results = [r for r in results if r.memory.memory_type == MemoryType.EMOTIONAL]

        if semantic_results:
            parts.append("\n[Known facts:]")
            for r in semantic_results:
                content = r.memory.summary or r.memory.content
                parts.append(f"- {content}")

        if episodic_results:
            parts.append("\n[Past conversations:]")
            for r in episodic_results:
                content = r.memory.summary or r.memory.content[:200]
                parts.append(f"- {content}")

        if emotional_results:
            parts.append("\n[Emotional context:]")
            for r in emotional_results:
                parts.append(f"- {r.memory.summary or r.memory.content[:100]}")

        context = "\n".join(parts)

        # Rough token limit (1 token ≈ 4 chars)
        max_chars = max_tokens * 4
        if len(context) > max_chars:
            context = context[:max_chars] + "\n[...truncated]"

        return context

    def _compute_ripple_depth(
        self,
        memory_id: str,
        seed_ids: list[str],
        activations: dict[str, float],
    ) -> int:
        """Estimate how many hops this memory is from the seeds.

        Based on the activation level — lower activation = more hops.
        """
        if memory_id in seed_ids:
            return 0
        activation = activations.get(memory_id, 0)
        if activation > 0.5:
            return 1
        elif activation > 0.2:
            return 2
        else:
            return 3
