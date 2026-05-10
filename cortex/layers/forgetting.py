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

from ..types import Memory, MemoryType
from ..protocols import Embedder, StorageBackend
from ..utils.text import extract_keywords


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

        # 1. Find the relationship entry itself
        rel_results = self.storage.search_by_keywords(
            ["__relationship__", person_name.lower()],
            user_id=user_id, limit=50,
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
        all_embeddings = self.storage.get_all_embeddings(
            user_id=user_id, include_archived=True,
        )
        for mem_id, emb in all_embeddings:
            if mem_id in seen_ids:
                continue
            sim = self.embedder.similarity(name_embedding, emb)
            if sim > 0.4:
                mem = self.storage.get_memory(mem_id)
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

        restored_ids = []
        for mem, _score in results:
            if (mem.metadata.get("forgotten")
                    and mem.metadata.get("forgotten_at", 0) > cutoff):
                mem.metadata.pop("forgotten", None)
                mem.metadata.pop("forgotten_at", None)
                mem.metadata.pop("forgotten_reason", None)
                mem.base_strength = 0.3  # Restore to a modest strength
                mem.decay_rate = 0.05  # Restore normal decay
                self.storage.update_memory(mem)
                self.storage.unarchive_memories([mem.id])
                restored_ids.append(mem.id)

        return {
            "restored_count": len(restored_ids),
            "memory_ids": restored_ids,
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

        # Keyword search
        if keywords:
            kw_results = self.storage.search_by_keywords(
                list(keywords), user_id=user_id, limit=100,
                include_archived=True,
            )
            for mem, score in kw_results:
                if score > 0.3:
                    matches[mem.id] = mem

        # Vector search
        all_embeddings = self.storage.get_all_embeddings(
            user_id=user_id, include_archived=True,
        )
        for mem_id, emb in all_embeddings:
            if mem_id in matches:
                continue
            sim = self.embedder.similarity(embedding, emb)
            if sim > similarity_threshold:
                mem = self.storage.get_memory(mem_id)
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
        affected_ids = []

        for mem in memories:
            if mem.user_id != user_id:
                continue

            if mode == "delete":
                self.storage.delete_memory(mem.id)
                affected_ids.append(mem.id)
            else:
                # Suppress: mark as forgotten but keep on disk
                mem.metadata["forgotten"] = True
                mem.metadata["forgotten_at"] = time.time()
                mem.metadata["forgotten_reason"] = reason
                mem.tags.add("__forgotten__")
                # Zero out strength so it never surfaces in retrieval
                mem.base_strength = 0.0
                mem.decay_rate = 1.0  # Rapid decay
                self.storage.update_memory(mem)
                # Also archive it
                self.storage.archive_memories([mem.id])
                affected_ids.append(mem.id)

        return {
            "affected_count": len(affected_ids),
            "memory_ids": affected_ids,
            "mode": mode,
            "reason": reason,
        }
