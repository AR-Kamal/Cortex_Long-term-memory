"""
Associative Memory Graph

The key innovation that separates Cortex from flat memory stores.
Memories aren't isolated documents — they're connected in a graph
where edges represent relationships: temporal, causal, thematic,
emotional, identity-based.

This enables "ripple retrieval" — when you recall one memory,
activation spreads through the graph and pulls in related memories
you might not have found with simple keyword or vector search.

Think of it like how thinking about "birthday" might trigger memories
of a specific party → the friend who was there → a conversation
you had with that friend about movies → a movie recommendation.
"""

from __future__ import annotations

import time
from typing import Optional

from ..types import Association, AssociationType, Memory
from ..protocols import StorageBackend


class AssociationGraph:
    """Manages the memory association graph.

    Handles creation, traversal, and maintenance of edges between memories.
    """

    def __init__(
        self,
        storage: StorageBackend,
        max_associations_per_memory: int = 20,
        auto_associate_threshold: float = 0.5,
        temporal_window_seconds: float = 300,
    ) -> None:
        self.storage = storage
        self.max_per_memory = max_associations_per_memory
        self.auto_threshold = auto_associate_threshold
        self.temporal_window = temporal_window_seconds

    def link(
        self,
        source: Memory,
        target: Memory,
        assoc_type: AssociationType,
        strength: float = 0.5,
        metadata: dict | None = None,
    ) -> Association:
        """Create an association between two memories."""
        assoc = Association(
            source_id=source.id,
            target_id=target.id,
            association_type=assoc_type,
            strength=strength,
            metadata=metadata or {},
        )
        self.storage.store_association(assoc)
        return assoc

    def auto_associate(
        self,
        new_memory: Memory,
        recent_memories: list[Memory],
        embedder=None,
    ) -> list[Association]:
        """Automatically create associations for a new memory.

        This is called whenever a new memory is stored. It creates:
        1. Temporal links to memories from the same time window
        2. Thematic links to semantically similar memories
        3. Emotional links to memories with similar emotional states
        4. Identity links to memories about the same entities
        """
        associations = []

        for other in recent_memories:
            if other.id == new_memory.id:
                continue

            # Temporal association: memories close in time
            time_diff = abs(new_memory.created_at - other.created_at)
            if time_diff < self.temporal_window:
                temporal_strength = 1.0 - (time_diff / self.temporal_window)
                assoc = self.link(
                    new_memory, other,
                    AssociationType.TEMPORAL,
                    strength=temporal_strength * 0.7,
                )
                associations.append(assoc)

            # Thematic association: similar embeddings
            if (
                embedder
                and new_memory.embedding
                and other.embedding
            ):
                sim = embedder.similarity(new_memory.embedding, other.embedding)
                if sim > self.auto_threshold:
                    assoc = self.link(
                        new_memory, other,
                        AssociationType.THEMATIC,
                        strength=sim,
                    )
                    associations.append(assoc)

            # Emotional association: similar emotional states
            if new_memory.emotion.intensity() > 0.3 and other.emotion.intensity() > 0.3:
                emo_sim = new_memory.emotion.similarity(other.emotion)
                if emo_sim > 0.6:
                    assoc = self.link(
                        new_memory, other,
                        AssociationType.EMOTIONAL,
                        strength=emo_sim * 0.6,
                    )
                    associations.append(assoc)

            # Shared tags → identity/thematic link
            shared_tags = new_memory.tags & other.tags
            if shared_tags:
                tag_strength = min(len(shared_tags) / 3, 1.0)
                assoc = self.link(
                    new_memory, other,
                    AssociationType.IDENTITY,
                    strength=tag_strength * 0.5,
                )
                associations.append(assoc)

        # Enforce max associations limit (keep strongest)
        self._enforce_limit(new_memory.id)
        return associations

    def get_neighbors(
        self,
        memory_id: str,
        assoc_type: AssociationType | None = None,
        min_strength: float = 0.1,
    ) -> list[tuple[str, float, AssociationType]]:
        """Get neighboring memory IDs with their connection strength.

        Returns list of (neighbor_id, strength, type) tuples.
        """
        all_assocs = self.storage.get_associations(memory_id)
        neighbors = []

        for assoc in all_assocs:
            if assoc.strength < min_strength:
                continue
            if assoc_type and assoc.association_type != assoc_type:
                continue

            # Determine which end is the neighbor
            neighbor_id = (
                assoc.target_id if assoc.source_id == memory_id
                else assoc.source_id
            )
            neighbors.append((neighbor_id, assoc.strength, assoc.association_type))

        # Sort by strength descending
        neighbors.sort(key=lambda x: x[1], reverse=True)
        return neighbors

    def get_neighbors_batch(
        self,
        memory_ids: list[str],
        min_strength: float = 0.1,
    ) -> dict[str, list[tuple[str, float, AssociationType]]]:
        """Get neighbors for multiple memory IDs in a single DB query.

        Returns {memory_id: [(neighbor_id, strength, type), ...]}.
        Much faster than calling get_neighbors() per ID during ripple.
        """
        assocs_by_id = self.storage.get_associations_batch(memory_ids)
        result: dict[str, list[tuple[str, float, AssociationType]]] = {}

        for mid, assocs in assocs_by_id.items():
            neighbors = []
            for assoc in assocs:
                if assoc.strength < min_strength:
                    continue
                neighbor_id = (
                    assoc.target_id if assoc.source_id == mid
                    else assoc.source_id
                )
                neighbors.append((neighbor_id, assoc.strength, assoc.association_type))
            neighbors.sort(key=lambda x: x[1], reverse=True)
            result[mid] = neighbors

        return result

    def ripple(
        self,
        seed_ids: list[str],
        max_depth: int = 3,
        decay_factor: float = 0.6,
        min_activation: float = 0.1,
        max_total: int = 50,
    ) -> dict[str, float]:
        """Spreading activation through the association graph.

        Starting from seed memories, activation "ripples" outward through
        associations. Each hop reduces activation by decay_factor.
        Returns a dict of {memory_id: activation_level}.

        Uses batch association loading — one SQL query per depth level
        instead of one per frontier node.
        """
        # Initialize activation for seeds
        activation: dict[str, float] = {}
        for seed_id in seed_ids:
            activation[seed_id] = 1.0

        # BFS with decaying activation
        frontier = [(sid, 1.0) for sid in seed_ids]
        visited = set(seed_ids)

        for depth in range(max_depth):
            next_frontier = []
            current_decay = decay_factor ** (depth + 1)

            # Batch-load all neighbors for this frontier in one query
            frontier_ids = [mid for mid, _ in frontier]
            all_neighbors = self.get_neighbors_batch(frontier_ids)

            for memory_id, parent_activation in frontier:
                neighbors = all_neighbors.get(memory_id, [])

                for neighbor_id, strength, _ in neighbors:
                    if len(activation) >= max_total:
                        break

                    # Activation = parent's activation * edge strength * depth decay
                    new_activation = parent_activation * strength * current_decay

                    if new_activation < min_activation:
                        continue

                    if neighbor_id in activation:
                        # Merge activations (multiple paths reinforce)
                        activation[neighbor_id] = max(
                            activation[neighbor_id], new_activation
                        )
                    else:
                        activation[neighbor_id] = new_activation

                    if neighbor_id not in visited:
                        visited.add(neighbor_id)
                        next_frontier.append((neighbor_id, new_activation))

            frontier = next_frontier
            if not frontier:
                break

        return activation

    def reinforce_path(self, memory_ids: list[str], bonus: float = 0.05) -> None:
        """Reinforce associations along a retrieval path.

        When memories are retrieved together, their connections strengthen.
        This implements Hebbian learning: "neurons that fire together wire together."

        Uses batch loading — one query for all path nodes instead of N queries.
        """
        if len(memory_ids) < 2:
            return

        # Batch-load all associations for path nodes in one query
        all_assocs = self.storage.get_associations_batch(memory_ids)

        # Build a set of consecutive pairs for fast lookup
        pairs = set()
        for i in range(len(memory_ids) - 1):
            pairs.add((memory_ids[i], memory_ids[i + 1]))
            pairs.add((memory_ids[i + 1], memory_ids[i]))  # Either direction

        # Find and reinforce associations that connect consecutive path nodes
        for mid in memory_ids:
            for assoc in all_assocs.get(mid, []):
                pair = (assoc.source_id, assoc.target_id)
                if pair in pairs:
                    assoc.reinforce(bonus)
                    self.storage.store_association(assoc)
                    # Remove the pair so we don't reinforce the same edge twice
                    pairs.discard(pair)
                    pairs.discard((pair[1], pair[0]))

    def _enforce_limit(self, memory_id: str) -> None:
        """Keep only the strongest associations for a memory."""
        assocs = self.storage.get_outgoing_associations(memory_id)
        if len(assocs) <= self.max_per_memory:
            return

        # Keep top-N by strength, delete the rest
        assocs.sort(key=lambda a: a.strength, reverse=True)
        for assoc in assocs[self.max_per_memory:]:
            self.storage.delete_association(assoc.id)
