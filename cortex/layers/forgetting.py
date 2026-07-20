"""
Selective Forgetting — Respectful Memory Deletion

An entertainment AI must respect privacy. When a user says:
  "Forget what I told you about my ex"
  "Delete everything about my job search"
  "I don't want you to remember my birthday"

The AI needs to find and remove the right memories — precisely.
Not too broad (don't wipe unrelated memories) and not too narrow
(don't leave fragments that reconstruct what was said).

Two modes:
  SUPPRESS — Memory is marked as forgotten (kept on disk but excluded
             from all retrieval). Recoverable with undo. This is the
             default because it's safer.
  DELETE   — Memory is permanently removed. Irreversible. Used when
             the user explicitly wants data gone.

This is not just a nice-to-have — in many jurisdictions (GDPR, CCPA),
the right to be forgotten is a legal requirement.
"""

from __future__ import annotations

import time

from ..types import Association, AssociationType, Memory, MemoryType
from ..protocols import Embedder, StorageBackend
from ..retrieval.vector_index import vector_search
from ..utils.text import extract_keywords


_VALID_FORGET_MODES = frozenset({"suppress", "delete"})


class SelectiveForgetting:
    """Handles targeted memory deletion and suppression.

    Supports forgetting by:
    - Topic: "Forget what I said about cooking"
    - Person: "Forget everything about Sarah"
    - Time range: "Forget our conversation last Tuesday"
    - Specific memory: "Forget that I told you my birthday"
    """

    def __init__(self, storage: StorageBackend, embedder: Embedder) -> None:
        self.storage = storage
        self.embedder = embedder

    def forget_topic(
        self,
        topic: str,
        user_id: str = "default",
        mode: str = "suppress",
        similarity_threshold: float = 0.35,
    ) -> dict:
        """Forget all memories related to a topic.

        "Forget what I told you about my job search"
        → finds all memories about job/career/work search and removes them.

        Args:
            topic: The topic to forget (natural language)
            user_id: Whose memories to forget
            mode: "suppress" (recoverable) or "delete" (permanent)
            similarity_threshold: How similar a memory must be to the topic

        Returns:
            Dict with affected_count, memory_ids, and mode.
        """
        topic_embedding = self.embedder.embed(topic)
        topic_keywords = set(extract_keywords(topic, top_k=10))

        # Search by both vector similarity and keywords
        matches = self._find_matching_memories(
            user_id=user_id,
            embedding=topic_embedding,
            keywords=topic_keywords,
            similarity_threshold=similarity_threshold,
        )

        return self._apply_forgetting(matches, mode, user_id, reason=f"topic:{topic}")

    def forget_person(
        self,
        person_name: str,
        user_id: str = "default",
        mode: str = "suppress",
    ) -> dict:
        """Forget everything about a specific person.

        "Forget everything about my ex Sarah"
        → removes relationship entry + all memories mentioning Sarah.

        Args:
            person_name: The person's name
            user_id: Whose memories to search
            mode: "suppress" or "delete"

        Returns:
            Dict with affected_count, memory_ids, and mode.
        """
        matches = []

        # 1. Find the relationship entry itself (SEMANTIC memories)
        rel_results = self.storage.search_by_keywords(
            ["__relationship__", person_name.lower()],
            user_id=user_id, limit=50,
            memory_type=MemoryType.SEMANTIC,
        )
        for mem, _score in rel_results:
            if mem.metadata.get("person_name", "").lower() == person_name.lower():
                matches.append(mem)

        # 2. Find all memories mentioning this person by name
        name_results = self.storage.search_by_keywords(
            [person_name.lower()], user_id=user_id, limit=200,
        )
        seen_ids = {m.id for m in matches}
        for mem, _score in name_results:
            if mem.id not in seen_ids and person_name.lower() in mem.content.lower():
                matches.append(mem)
                seen_ids.add(mem.id)

        # 3. Vector search for content about this person
        name_embedding = self.embedder.embed(person_name)
        try:
            vec_results = self.storage.search_by_vector(
                name_embedding, user_id=user_id, limit=200,
                threshold=0.4, include_archived=True,
            )
        except AttributeError:
            all_embeddings = self.storage.get_all_embeddings(
                user_id=user_id, include_archived=True,
            )
            vec_results = []
            for mid, emb in all_embeddings:
                sim = self.embedder.similarity(name_embedding, emb)
                if sim > 0.4:
                    vec_results.append((mid, sim))

        candidate_ids = [mid for mid, _ in vec_results if mid not in seen_ids]
        if candidate_ids:
            batch = self.storage.get_memories_batch(candidate_ids)
            for mem_id in candidate_ids:
                mem = batch.get(mem_id)
                if mem and person_name.lower() in mem.content.lower():
                    matches.append(mem)
                    seen_ids.add(mem_id)

        return self._apply_forgetting(
            matches, mode, user_id, reason=f"person:{person_name}",
        )

    def forget_time_range(
        self,
        start_time: float,
        end_time: float,
        user_id: str = "default",
        mode: str = "suppress",
    ) -> dict:
        """Forget all memories from a specific time range.

        "Forget our conversation last Tuesday"
        → removes all memories created in that time window.

        Args:
            start_time: Start of the window (Unix timestamp)
            end_time: End of the window (Unix timestamp)
            user_id: Whose memories to forget
            mode: "suppress" or "delete"

        Returns:
            Dict with affected_count, memory_ids, and mode.
        """
        memories = self.storage.search_by_time_window(
            user_id=user_id,
            start_time=start_time,
            end_time=end_time,
            limit=1000,
            include_archived=True,
        )
        return self._apply_forgetting(
            memories, mode, user_id,
            reason=f"time_range:{start_time:.0f}-{end_time:.0f}",
        )

    def forget_session(
        self,
        session_id: str,
        user_id: str = "default",
        mode: str = "suppress",
    ) -> dict:
        """Forget an entire conversation session.

        "Forget everything from our last conversation"
        """
        memories = self.storage.get_memories_by_session(
            session_id=session_id, user_id=user_id,
        )
        return self._apply_forgetting(
            memories, mode, user_id, reason=f"session:{session_id}",
        )

    def undo_forget(self, user_id: str = "default") -> dict:
        """Undo the last suppression (unsuppress recently suppressed memories).

        Only works for suppress mode, not delete mode. Only restores
        memories suppressed in the last 24 hours.
        """
        cutoff = time.time() - 86400
        # Find recently suppressed memories by searching archived memories
        # that have the forgotten metadata flag
        results = self.storage.search_by_keywords(
            ["__forgotten__"], user_id=user_id, limit=200,
            include_archived=True,
        )

        to_restore: list[Memory] = []
        for mem, _score in results:
            if (mem.metadata.get("forgotten")
                    and mem.metadata.get("forgotten_at", 0) > cutoff):
                mem.base_strength = mem.metadata.pop("original_base_strength", 0.3)
                mem.decay_rate = mem.metadata.pop("original_decay_rate", 0.05)
                mem.metadata.pop("forgotten", None)
                mem.metadata.pop("forgotten_at", None)
                mem.metadata.pop("forgotten_reason", None)
                to_restore.append(mem)

        if to_restore:
            self.storage.update_memories_batch(to_restore)
            self.storage.unarchive_memories([m.id for m in to_restore])

            # Re-link co-restored memories that share a forget reason
            if len(to_restore) >= 2:
                new_assocs = []
                for i in range(len(to_restore) - 1):
                    new_assocs.append(Association(
                        source_id=to_restore[i].id,
                        target_id=to_restore[i + 1].id,
                        association_type=AssociationType.THEMATIC,
                        strength=0.3,
                    ))
                self.storage.store_associations_batch(new_assocs)

        return {
            "restored_count": len(to_restore),
            "memory_ids": [m.id for m in to_restore],
        }

    def preview_forget(
        self,
        topic: str,
        user_id: str = "default",
        similarity_threshold: float = 0.35,
    ) -> list[dict]:
        """Preview what would be forgotten without actually doing it.

        Returns summaries of memories that match the forgetting criteria.
        Useful for confirming before a destructive operation.
        """
        topic_embedding = self.embedder.embed(topic)
        topic_keywords = set(extract_keywords(topic, top_k=10))

        matches = self._find_matching_memories(
            user_id=user_id,
            embedding=topic_embedding,
            keywords=topic_keywords,
            similarity_threshold=similarity_threshold,
        )

        return [
            {
                "id": mem.id,
                "summary": mem.summary or mem.content[:100],
                "type": mem.memory_type.name,
                "created_at": mem.created_at,
                "strength": mem.current_strength,
            }
            for mem in matches
        ]

    # === Internal ===

    def _find_matching_memories(
        self,
        user_id: str,
        embedding: list[float],
        keywords: set[str],
        similarity_threshold: float,
    ) -> list[Memory]:
        """Find memories matching a topic by both vector and keyword search."""
        matches: dict[str, Memory] = {}

        if keywords:
            kw_results = self.storage.search_by_keywords(
                list(keywords), user_id=user_id, limit=100,
                include_archived=True,
            )
            for mem, score in kw_results:
                if score > 0.3:
                    matches[mem.id] = mem

        try:
            vec_results = self.storage.search_by_vector(
                embedding, user_id=user_id, limit=200,
                threshold=similarity_threshold, include_archived=True,
            )
        except AttributeError:
            all_embeddings = self.storage.get_all_embeddings(
                user_id=user_id, include_archived=True,
            )
            vec_results = []
            for mid, emb in all_embeddings:
                sim = self.embedder.similarity(embedding, emb)
                if sim > similarity_threshold:
                    vec_results.append((mid, sim))

        candidate_ids = [mid for mid, _ in vec_results if mid not in matches]
        if candidate_ids:
            batch = self.storage.get_memories_batch(candidate_ids)
            for mem_id in candidate_ids:
                mem = batch.get(mem_id)
                if mem and mem.user_id == user_id:
                    matches[mem_id] = mem

        return list(matches.values())

    def _apply_forgetting(
        self,
        memories: list[Memory],
        mode: str,
        user_id: str,
        reason: str,
    ) -> dict:
        """Apply forgetting to a list of memories."""
        if mode not in _VALID_FORGET_MODES:
            raise ValueError(
                f"mode must be 'suppress' or 'delete', got {mode!r}"
            )
        to_delete: list[str] = []
        to_suppress: list[Memory] = []

        for mem in memories:
            if mem.user_id != user_id:
                continue

            if mode == "delete":
                to_delete.append(mem.id)
            else:
                mem.metadata["forgotten"] = True
                mem.metadata["forgotten_at"] = time.time()
                mem.metadata["forgotten_reason"] = reason
                mem.metadata["original_base_strength"] = mem.base_strength
                mem.metadata["original_decay_rate"] = mem.decay_rate
                mem.tags.add("__forgotten__")
                mem.base_strength = 0.0
                mem.decay_rate = 1.0
                to_suppress.append(mem)

        if to_delete:
            self.storage.delete_memories_batch(to_delete)
        if to_suppress:
            self.storage.update_memories_batch(to_suppress)
            self.storage.archive_memories([m.id for m in to_suppress])

        affected_ids = to_delete + [m.id for m in to_suppress]

        return {
            "affected_count": len(affected_ids),
            "memory_ids": affected_ids,
            "mode": mode,
            "reason": reason,
        }
