"""
Protocols for Injectable Components

These define the interfaces that custom embedders and storage backends
must implement. Use them to swap in a different embedding model or
database without modifying any Cortex internals.

Usage:
    from cortex.protocols import Embedder, StorageBackend

    class MyEmbedder:  # no inheritance needed — just implement the methods
        dimensions = 768
        def embed(self, text: str) -> list[float]: ...
        def similarity(self, v1, v2) -> float: ...
        def update_idf(self, text: str) -> None: pass  # no-op
        def get_idf_state(self) -> dict: return {}
        def set_idf_state(self, state: dict) -> None: pass

    engine = CortexEngine(embedder=MyEmbedder())

Reference implementations:
    - Embedder:       cortex.embedding.builtin.BuiltinEmbedder
    - StorageBackend: cortex.storage.sqlite_backend.SQLiteBackend
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from .types import Association, Memory, MemoryType


@runtime_checkable
class Embedder(Protocol):
    """Interface for text embedding.

    Implement this to plug in sentence-transformers, OpenAI embeddings,
    or any other embedding model. Methods that don't apply (like IDF
    tracking) can be no-ops.
    """

    dimensions: int

    def embed(self, text: str) -> list[float]:
        """Embed text into a unit-normalized vector of length `dimensions`."""
        ...

    def similarity(self, vec1: list[float], vec2: list[float]) -> float:
        """Cosine similarity between two vectors. Returns float in [-1, 1]."""
        ...

    def update_idf(self, text: str) -> None:
        """Update document frequency statistics. No-op if not applicable."""
        ...

    def get_idf_state(self) -> dict[str, Any]:
        """Serialize IDF state for persistence. Return {} if stateless."""
        ...

    def set_idf_state(self, state: dict[str, Any]) -> None:
        """Restore IDF state. No-op if stateless."""
        ...


@runtime_checkable
class LLMProvider(Protocol):
    """Interface for LLM text generation.

    Implement this to plug in any LLM (OpenAI, Anthropic, local models)
    for higher-quality memory consolidation. The consolidator sends a
    prompt describing a cluster of memories and expects structured facts
    back.

    Usage:
        class MyLLM:
            def complete(self, prompt: str) -> str:
                return openai.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{"role": "user", "content": prompt}],
                ).choices[0].message.content

        engine = CortexEngine(config, llm=MyLLM())
    """

    def complete(self, prompt: str) -> str:
        """Send a prompt and return the completion text."""
        ...


@runtime_checkable
class StorageBackend(Protocol):
    """Interface for memory storage.

    Implement this to use a different database (Postgres, DuckDB,
    in-memory dict, etc.) instead of the default SQLite backend.

    All methods are required. See SQLiteBackend for a complete
    reference implementation with docstrings.
    """

    # --- Memory CRUD ---

    def store_memory(
        self, memory: Memory, keywords: list[str] | None = None,
    ) -> None: ...

    def get_memory(self, memory_id: str) -> Memory | None: ...

    def get_memories_batch(
        self, memory_ids: list[str],
    ) -> dict[str, Memory]: ...

    def update_memory(self, memory: Memory) -> None: ...

    def update_memories_batch(self, memories: list[Memory]) -> None: ...

    def delete_memory(self, memory_id: str) -> None: ...

    def delete_memories_batch(self, memory_ids: list[str]) -> int: ...

    # --- Memory Queries ---

    def get_memories_by_type(
        self, memory_type: MemoryType, user_id: str = "default",
        limit: int = 100, include_archived: bool = False,
    ) -> list[Memory]: ...

    def get_recent_memories(
        self, user_id: str = "default", limit: int = 20,
        session_id: str | None = None, include_archived: bool = False,
    ) -> list[Memory]: ...

    def search_by_keywords(
        self, keywords: list[str], user_id: str = "default", limit: int = 20,
        include_archived: bool = False,
        memory_type: MemoryType | None = None,
    ) -> list[tuple[Memory, float]]: ...

    def get_all_embeddings(
        self, user_id: str = "default", memory_type: MemoryType | None = None,
        include_archived: bool = False,
    ) -> list[tuple[str, list[float]]]: ...

    def count_memories(
        self, user_id: str = "default", include_archived: bool = False,
    ) -> dict[str, int]: ...

    def count_total(
        self, user_id: str = "default", include_archived: bool = False,
    ) -> int: ...

    def search_by_time_window(
        self, user_id: str = "default",
        start_time: float | None = None,
        end_time: float | None = None,
        limit: int = 50,
        include_archived: bool = False,
        memory_type: MemoryType | None = None,
    ) -> list[Memory]: ...
    # --- Sessions ---

    def get_session_history(
        self, user_id: str = "default", limit: int = 50,
    ) -> list[dict]: ...

    def get_memories_by_session(
        self, session_id: str, user_id: str = "default",
    ) -> list[Memory]: ...

    # --- Associations ---

    def store_association(self, assoc: Association) -> None: ...

    def store_associations_batch(self, assocs: list[Association]) -> None: ...

    def get_associations(self, memory_id: str) -> list[Association]: ...

    def get_associations_batch(
        self, memory_ids: list[str],
    ) -> dict[str, list[Association]]: ...

    def get_outgoing_associations(
        self, memory_id: str,
    ) -> list[Association]: ...

    def delete_association(self, assoc_id: str) -> None: ...

    def delete_associations_batch(
        self, assoc_ids: list[str],
    ) -> int: ...

    def delete_weak_associations(
        self, min_strength: float = 0.05,
        user_id: str | None = None,
    ) -> int: ...

    def get_all_associations_for_user(
        self, user_id: str = "default",
    ) -> list[Association]: ...

    def update_associations_batch(
        self, associations: list[Association],
    ) -> None: ...

    def refresh_memory_keywords(
        self, memory_id: str, keywords: list[str],
    ) -> None: ...

    # --- Maintenance ---

    def prune_dead_memories(
        self, min_strength: float = 0.01, user_id: str | None = None,
    ) -> int: ...

    def save_embedder_state(self, state: dict[str, Any]) -> None: ...

    def load_embedder_state(self) -> dict[str, Any] | None: ...

    def save_component_state(
        self, component: str, state: dict[str, Any],
    ) -> None: ...

    def load_component_state(
        self, component: str,
    ) -> dict[str, Any] | None: ...

    # --- Archival ---

    def archive_memories(self, memory_ids: list[str]) -> int: ...

    def unarchive_memories(self, memory_ids: list[str]) -> int: ...

    def archive_weak_memories(
        self, user_id: str = "default",
        max_strength: float = 0.15, min_age_days: float = 60,
        consolidated_only: bool = True, limit: int = 500,
    ) -> int: ...

    def enforce_memory_budget(
        self, user_id: str = "default", max_memories: int = 10000,
    ) -> int: ...

    # --- Stats ---

    def get_growth_stats(self, user_id: str = "default") -> dict[str, Any]: ...

    # --- Lifecycle ---

    def close(self) -> None: ...
