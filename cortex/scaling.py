"""
Multi-User Scaling — CortexManager

In production, an entertainment AI companion serves many users.
CortexManager handles the lifecycle of per-user CortexEngine instances:

- Each user gets an isolated engine with its own database
- Connections are pooled with LRU eviction
- Idle users' databases are closed to conserve resources
- New users are provisioned on first message
- User data can be deleted cleanly (GDPR, account deletion)

Usage:
    manager = CortexManager(CortexConfig(data_dir="./cortex_data"))

    # Get or create an engine for a user
    engine = manager.get_engine("user_alice")
    engine.store_message("user", "Hello!")
    results = engine.recall("what did we talk about?")

    # Later, on shutdown:
    manager.close_all()
"""

from __future__ import annotations

import threading
from collections import OrderedDict

from .config import CortexConfig
from .engine import CortexEngine
from .protocols import Embedder
from .storage.shard_manager import ShardManager


class CortexManager:
    """Manages per-user CortexEngine instances for multi-user deployments.

    Each user gets a fully isolated CortexEngine backed by their own
    SQLite database. The manager handles connection pooling, idle
    cleanup, and user lifecycle.

    For transformer embedders, pass a shared embedder instance to avoid
    loading the model once per user:

        embedder = TransformerEmbedder()
        manager = CortexManager(config, embedder=embedder)

    When NER is enabled in config, the spaCy model is loaded once and
    shared across all user engines automatically.
    """

    def __init__(
        self,
        config: CortexConfig | None = None,
        *,
        embedder: Embedder | None = None,
        llm=None,
    ) -> None:
        self.config = config or CortexConfig()
        self._shared_embedder = embedder
        self._shared_llm = llm
        self._shared_ner = CortexEngine._create_ner(self.config)
        self._shared_emotion = CortexEngine._create_emotion_detector(self.config)
        self._shard_mgr = ShardManager(
            data_dir=self.config.data_dir,
            max_open=self.config.scale.max_open_shards,
            wal_mode=self.config.storage.wal_mode,
            idle_timeout=self.config.scale.idle_close_seconds,
            max_cache_embeddings=self.config.storage.max_cache_embeddings,
        )

        # LRU cache of active engines
        self._engines: OrderedDict[str, CortexEngine] = OrderedDict()
        self._lock = threading.Lock()

    def get_engine(self, user_id: str) -> CortexEngine:
        """Get (or create) the CortexEngine for a user.

        The engine is fully initialized and ready for store/recall.
        Creates the user's database on first access.
        """
        with self._lock:
            if user_id in self._engines:
                self._engines.move_to_end(user_id)
                return self._engines[user_id]

            # Build a per-user config pointing at their own database
            user_config = CortexConfig(
                storage=self.config.storage,
                embedding=self.config.embedding,
                ner=self.config.ner,
                emotion=self.config.emotion,
                decay=self.config.decay,
                retrieval=self.config.retrieval,
                consolidation=self.config.consolidation,
                graph=self.config.graph,
                sensory=self.config.sensory,
                scale=self.config.scale,
                user_id=user_id,
                data_dir=self.config.data_dir,
            )

            # If sharding is enabled, override the DB path to user's shard
            if self.config.scale.per_user_sharding:
                backend = self._shard_mgr.get_backend(user_id)
                engine = CortexEngine._from_backend(
                    user_config, backend,
                    embedder=self._shared_embedder,
                    ner=self._shared_ner,
                    emotion_detector=self._shared_emotion,
                    llm=self._shared_llm,
                )
            else:
                engine = CortexEngine(
                    user_config,
                    embedder=self._shared_embedder,
                    ner=self._shared_ner,
                    emotion_detector=self._shared_emotion,
                    llm=self._shared_llm,
                )

            self._engines[user_id] = engine
            return engine

    def release_engine(self, user_id: str) -> None:
        """Release a user's engine (end session, close connection).

        Call this when a user disconnects or goes idle. The engine
        will be recreated on next access.
        """
        with self._lock:
            engine = self._engines.pop(user_id, None)
        if engine:
            engine.close()
        if self.config.scale.per_user_sharding:
            self._shard_mgr.close_user(user_id)

    def export_user_data(self, user_id: str) -> dict:
        """Export all data for a user (GDPR data portability)."""
        engine = self.get_engine(user_id)
        return engine.export_user_data()

    def delete_user(self, user_id: str) -> None:
        """Permanently delete all data for a user.

        Closes the engine, removes the database file. Irreversible.
        """
        self.release_engine(user_id)
        if self.config.scale.per_user_sharding:
            self._shard_mgr.delete_user_data(user_id)

    def list_users(self) -> list[str]:
        """List all users who have stored data."""
        if self.config.scale.per_user_sharding:
            return self._shard_mgr.list_users()
        # Without sharding, we'd need to query the single DB
        # for distinct user_ids — not implemented here.
        return list(self._engines.keys())

    def active_users(self) -> list[str]:
        """List users with currently open engines."""
        return list(self._engines.keys())

    def close_idle(self) -> int:
        """Close idle database connections. Returns count closed.

        Call this periodically (e.g., every few minutes) to free
        resources from users who haven't interacted recently.
        """
        closed = self._shard_mgr.close_idle()

        # Remove engine references whose shards were just closed
        with self._lock:
            active_shards = self._shard_mgr.active_user_ids()
            stale = [uid for uid in self._engines if uid not in active_shards]
            for uid in stale:
                self._engines.pop(uid, None)

        return closed

    def disk_usage(self) -> dict[str, int]:
        """Get disk usage in bytes per user. Useful for monitoring."""
        return self._shard_mgr.disk_usage()

    def close_all(self) -> None:
        """Shut down all engines and connections. Call on application exit."""
        with self._lock:
            for engine in self._engines.values():
                try:
                    engine.close()
                except Exception:
                    pass
            self._engines.clear()
        self._shard_mgr.close_all()

    @property
    def open_count(self) -> int:
        """Number of currently open user connections."""
        return self._shard_mgr.open_count

    def __enter__(self) -> CortexManager:
        return self

    def __exit__(self, *args) -> None:
        self.close_all()
