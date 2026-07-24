"""
SQLite Storage Backend for Cortex Memory System.

Uses SQLite with WAL mode for fast concurrent reads — perfect for
an entertainment companion that needs to read memories while writing new ones.

Design choices:
- Embeddings stored as BLOBs (packed floats) for compact storage
- Inverted keyword index for fast text-based filtering
- Separate tables for memories, associations, and keywords
- WAL mode for non-blocking reads during writes
- In-memory embedding cache to avoid repeated deserialization
- Unique constraint on associations to prevent duplicates
- Memory archival: old weak memories move to archived state instead of
  being deleted, so they can be recovered for deep recall if needed
- Budget enforcement: configurable per-user memory cap with automatic
  archival of weakest memories when the limit is exceeded
"""

from __future__ import annotations

import json
import sqlite3
import struct
import threading
import time
from pathlib import Path
from typing import Any

from ..types import (
    Association, AssociationType, EmotionalState, EmotionalTone,
    Memory, MemoryType,
)
from ..retrieval.vector_index import IVFIndex


def _pack_embedding(vec: list[float]) -> bytes:
    """Pack a float vector into compact bytes."""
    return struct.pack(f"{len(vec)}f", *vec)


def _unpack_embedding(data: bytes) -> list[float]:
    """Unpack bytes back to a float vector."""
    n = len(data) // 4
    return list(struct.unpack(f"{n}f", data))


class SQLiteBackend:
    """SQLite-based storage for the Cortex memory system.

    Thread-safe via connection-per-thread pattern.
    Uses WAL mode for concurrent read/write performance.
    """

    def __init__(
        self,
        db_path: str | Path,
        wal_mode: bool = True,
        max_cache_embeddings: int = 5000,
    ) -> None:
        self.db_path = str(db_path)
        self.wal_mode = wal_mode
        self.max_cache_embeddings = max_cache_embeddings
        self._local = threading.local()
        self._all_conns: list[sqlite3.Connection] = []
        self._conn_list_lock = threading.Lock()

        # In-memory embedding cache (lazy-loaded on first vector search)
        self._emb_cache: dict[str, list[float]] | None = None
        self._emb_meta: dict[str, tuple[str, str]] | None = None
        self._emb_archived: dict[str, bool] | None = None
        self._emb_cache_complete: bool = False
        self._emb_lock = threading.Lock()

        self._vector_index = IVFIndex()
        self._vector_index_key: tuple | None = None

        self._init_db()

    @property
    def _conn(self) -> sqlite3.Connection:
        if not hasattr(self._local, "conn") or self._local.conn is None:
            conn = sqlite3.connect(self.db_path, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            if self.wal_mode:
                conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA cache_size=-64000")  # 64MB cache
            self._local.conn = conn
            with self._conn_list_lock:
                self._all_conns.append(conn)
        return self._local.conn

    def _init_db(self) -> None:
        conn = self._conn
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                content TEXT NOT NULL,
                summary TEXT DEFAULT '',
                memory_type TEXT NOT NULL,
                created_at REAL NOT NULL,
                last_accessed REAL NOT NULL,
                base_strength REAL DEFAULT 0.5,
                access_count INTEGER DEFAULT 0,
                decay_rate REAL DEFAULT 0.05,
                reinforcement_bonus REAL DEFAULT 0.1,
                emotion_valence REAL DEFAULT 0.0,
                emotion_arousal REAL DEFAULT 0.0,
                emotion_tone TEXT DEFAULT 'neutral',
                embedding BLOB,
                session_id TEXT DEFAULT '',
                user_id TEXT DEFAULT 'default',
                metadata TEXT DEFAULT '{}',
                tags TEXT DEFAULT '[]',
                archived INTEGER DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS associations (
                id TEXT PRIMARY KEY,
                source_id TEXT NOT NULL,
                target_id TEXT NOT NULL,
                association_type TEXT NOT NULL,
                strength REAL DEFAULT 0.5,
                created_at REAL NOT NULL,
                metadata TEXT DEFAULT '{}',
                FOREIGN KEY (source_id) REFERENCES memories(id) ON DELETE CASCADE,
                FOREIGN KEY (target_id) REFERENCES memories(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS keywords (
                memory_id TEXT NOT NULL,
                keyword TEXT NOT NULL,
                weight REAL DEFAULT 1.0,
                PRIMARY KEY (memory_id, keyword),
                FOREIGN KEY (memory_id) REFERENCES memories(id) ON DELETE CASCADE
            );

            -- Embedder state persistence (IDF statistics)
            CREATE TABLE IF NOT EXISTS embedder_state (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            -- Indexes for fast retrieval
            CREATE INDEX IF NOT EXISTS idx_memories_type ON memories(memory_type);
            CREATE INDEX IF NOT EXISTS idx_memories_user ON memories(user_id);
            CREATE INDEX IF NOT EXISTS idx_memories_session ON memories(session_id);
            CREATE INDEX IF NOT EXISTS idx_memories_created ON memories(created_at);
            CREATE INDEX IF NOT EXISTS idx_memories_strength ON memories(base_strength);
            CREATE INDEX IF NOT EXISTS idx_memories_type_user ON memories(memory_type, user_id);

            CREATE INDEX IF NOT EXISTS idx_assoc_source ON associations(source_id);
            CREATE INDEX IF NOT EXISTS idx_assoc_target ON associations(target_id);
            CREATE INDEX IF NOT EXISTS idx_assoc_type ON associations(association_type);

            CREATE INDEX IF NOT EXISTS idx_keywords_keyword ON keywords(keyword);
            CREATE INDEX IF NOT EXISTS idx_keywords_memory ON keywords(memory_id);

            CREATE INDEX IF NOT EXISTS idx_memories_archived ON memories(archived);
            CREATE INDEX IF NOT EXISTS idx_memories_user_archived ON memories(user_id, archived);
        """)
        conn.commit()

        # Schema versioning — tracks which migrations have run
        conn.execute(
            "CREATE TABLE IF NOT EXISTS schema_version "
            "(version INTEGER PRIMARY KEY)"
        )
        conn.commit()
        row = conn.execute(
            "SELECT MAX(version) as v FROM schema_version"
        ).fetchone()
        schema_v = row["v"] if row and row["v"] is not None else 0

        if schema_v < 1:
            try:
                conn.execute(
                    "ALTER TABLE memories ADD COLUMN archived INTEGER DEFAULT 0"
                )
                conn.commit()
            except sqlite3.OperationalError:
                pass
            conn.execute("""
                DELETE FROM associations WHERE rowid NOT IN (
                    SELECT MIN(rowid) FROM associations
                    GROUP BY source_id, target_id, association_type
                )
            """)
            conn.commit()
            try:
                conn.execute("""
                    CREATE UNIQUE INDEX idx_assoc_unique
                    ON associations(source_id, target_id, association_type)
                """)
                conn.commit()
            except sqlite3.OperationalError:
                pass
            conn.execute("INSERT OR REPLACE INTO schema_version VALUES (1)")
            conn.commit()

    # === Memory CRUD ===

    def store_memory(self, memory: Memory, keywords: list[str] | None = None) -> None:
        conn = self._conn
        embedding_blob = _pack_embedding(memory.embedding) if memory.embedding else None

        conn.execute(
            """INSERT INTO memories
            (id, content, summary, memory_type, created_at, last_accessed,
             base_strength, access_count, decay_rate, reinforcement_bonus,
             emotion_valence, emotion_arousal, emotion_tone, embedding,
             session_id, user_id, metadata, tags, archived)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                memory.id, memory.content, memory.summary,
                memory.memory_type.name, memory.created_at, memory.last_accessed,
                memory.base_strength, memory.access_count, memory.decay_rate,
                memory.reinforcement_bonus, memory.emotion.valence,
                memory.emotion.arousal, memory.emotion.tone.value,
                embedding_blob, memory.session_id, memory.user_id,
                json.dumps(memory.metadata), json.dumps(list(memory.tags)),
                getattr(memory, 'archived', False),
            ),
        )

        # Update keyword index — accepts plain strings or (keyword, weight) tuples
        if keywords:
            conn.execute("DELETE FROM keywords WHERE memory_id = ?", (memory.id,))
            seen: set[str] = set()
            rows = []
            for entry in keywords:
                if isinstance(entry, tuple):
                    kw, weight = entry
                else:
                    kw, weight = entry, 1.0
                if kw not in seen:
                    seen.add(kw)
                    rows.append((memory.id, kw, weight))
            conn.executemany(
                "INSERT INTO keywords (memory_id, keyword, weight) VALUES (?, ?, ?)",
                rows,
            )

        conn.commit()

        with self._emb_lock:
            if self._emb_cache is not None and memory.embedding:
                self._emb_cache[memory.id] = memory.embedding
                self._emb_meta[memory.id] = (memory.user_id, memory.memory_type.name)
                self._emb_archived[memory.id] = False
                self._vector_index.add(memory.id, memory.embedding)

    def get_memory(self, memory_id: str) -> Memory | None:
        row = self._conn.execute(
            "SELECT * FROM memories WHERE id = ?", (memory_id,)
        ).fetchone()
        if row is None:
            return None
        return self._row_to_memory(row)

    def get_memories_batch(self, memory_ids: list[str]) -> dict[str, Memory]:
        """Fetch multiple memories by ID in a single query."""
        if not memory_ids:
            return {}
        placeholders = ",".join("?" * len(memory_ids))
        rows = self._conn.execute(
            f"SELECT * FROM memories WHERE id IN ({placeholders})",
            memory_ids,
        ).fetchall()
        return {row["id"]: self._row_to_memory(row) for row in rows}

    def update_memory(self, memory: Memory) -> None:
        """Update an existing memory (e.g., after reinforcement)."""
        conn = self._conn
        embedding_blob = _pack_embedding(memory.embedding) if memory.embedding else None
        conn.execute(
            """UPDATE memories SET
                content = ?, last_accessed = ?, access_count = ?,
                base_strength = ?, decay_rate = ?, reinforcement_bonus = ?,
                emotion_valence = ?, emotion_arousal = ?, emotion_tone = ?,
                summary = ?, embedding = ?, metadata = ?, tags = ?
            WHERE id = ?""",
            (
                memory.content,
                memory.last_accessed, memory.access_count,
                memory.base_strength, memory.decay_rate, memory.reinforcement_bonus,
                memory.emotion.valence, memory.emotion.arousal, memory.emotion.tone.value,
                memory.summary, embedding_blob,
                json.dumps(memory.metadata), json.dumps(list(memory.tags)),
                memory.id,
            ),
        )
        conn.commit()

        # Sync embedding cache
        with self._emb_lock:
            if self._emb_cache is not None:
                if memory.embedding:
                    self._emb_cache[memory.id] = memory.embedding
                else:
                    self._emb_cache.pop(memory.id, None)
                    if self._emb_meta is not None:
                        self._emb_meta.pop(memory.id, None)
                    if self._emb_archived is not None:
                        self._emb_archived.pop(memory.id, None)

    def update_memories_batch(self, memories: list[Memory]) -> None:
        """Update multiple memories in a single transaction."""
        if not memories:
            return
        conn = self._conn
        conn.execute("BEGIN")
        try:
            for memory in memories:
                embedding_blob = _pack_embedding(memory.embedding) if memory.embedding else None
                conn.execute(
                    """UPDATE memories SET
                        content = ?, last_accessed = ?, access_count = ?,
                        base_strength = ?, decay_rate = ?, reinforcement_bonus = ?,
                        emotion_valence = ?, emotion_arousal = ?, emotion_tone = ?,
                        summary = ?, embedding = ?, metadata = ?, tags = ?
                    WHERE id = ?""",
                    (
                        memory.content,
                        memory.last_accessed, memory.access_count,
                        memory.base_strength, memory.decay_rate, memory.reinforcement_bonus,
                        memory.emotion.valence, memory.emotion.arousal, memory.emotion.tone.value,
                        memory.summary, embedding_blob,
                        json.dumps(memory.metadata), json.dumps(list(memory.tags)),
                        memory.id,
                    ),
                )
            conn.commit()
        except Exception:
            conn.rollback()
            raise

        with self._emb_lock:
            if self._emb_cache is not None:
                for memory in memories:
                    if memory.embedding:
                        self._emb_cache[memory.id] = memory.embedding
                    else:
                        self._emb_cache.pop(memory.id, None)
                        if self._emb_meta is not None:
                            self._emb_meta.pop(memory.id, None)
                        if self._emb_archived is not None:
                            self._emb_archived.pop(memory.id, None)

    def delete_memory(self, memory_id: str) -> None:
        conn = self._conn
        conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
        conn.commit()

        with self._emb_lock:
            if self._emb_cache is not None:
                self._emb_cache.pop(memory_id, None)
                self._emb_meta.pop(memory_id, None)
                self._emb_archived.pop(memory_id, None)
                self._vector_index.remove(memory_id)

    def delete_memories_batch(self, memory_ids: list[str]) -> int:
        """Delete multiple memories in a single transaction."""
        if not memory_ids:
            return 0
        conn = self._conn
        placeholders = ",".join("?" * len(memory_ids))
        cursor = conn.execute(
            f"DELETE FROM memories WHERE id IN ({placeholders})",
            memory_ids,
        )
        conn.commit()

        with self._emb_lock:
            if self._emb_cache is not None:
                for mid in memory_ids:
                    self._emb_cache.pop(mid, None)
                    self._emb_meta.pop(mid, None)
                    self._emb_archived.pop(mid, None)

        return cursor.rowcount

    # === Querying ===

    def get_memories_by_type(
        self, memory_type: MemoryType, user_id: str = "default", limit: int = 100,
        include_archived: bool = False,
    ) -> list[Memory]:
        archive_clause = "" if include_archived else "AND archived = 0"
        rows = self._conn.execute(
            f"""SELECT * FROM memories
            WHERE memory_type = ? AND user_id = ? {archive_clause}
            ORDER BY last_accessed DESC LIMIT ?""",
            (memory_type.name, user_id, limit),
        ).fetchall()
        return [self._row_to_memory(r) for r in rows]

    def get_emotional_memories_filtered(
        self,
        user_id: str = "default",
        memory_type: str | None = None,
        tone: str | None = None,
        valence_range: tuple[float, float] | None = None,
        limit: int = 100,
    ) -> list[Memory]:
        """Get emotional memories with optional tone/valence pre-filtering."""
        mt = memory_type or "EMOTIONAL"
        conditions = [
            "memory_type = ?",
            "user_id = ?",
            "archived = 0",
        ]
        params: list = [mt, user_id]

        if tone is not None:
            conditions.append("emotion_tone = ?")
            params.append(tone)

        if valence_range is not None:
            conditions.append("emotion_valence BETWEEN ? AND ?")
            params.extend(valence_range)

        params.append(limit)
        rows = self._conn.execute(
            f"""SELECT * FROM memories
            WHERE {' AND '.join(conditions)}
            ORDER BY last_accessed DESC LIMIT ?""",
            params,
        ).fetchall()
        return [self._row_to_memory(r) for r in rows]

    def get_mood_snapshots(
        self, user_id: str = "default", since: float = 0, limit: int = 500,
    ) -> list[Memory]:
        """Get mood snapshot memories via direct SQL query.

        Faster than keyword search for this structural query.
        """
        rows = self._conn.execute(
            """SELECT * FROM memories
            WHERE user_id = ? AND memory_type = 'SEMANTIC'
            AND json_extract(metadata, '$.mood_snapshot') = 1
            AND created_at >= ?
            ORDER BY created_at DESC LIMIT ?""",
            (user_id, since, limit),
        ).fetchall()
        return [self._row_to_memory(r) for r in rows]

    def get_recent_memories(
        self, user_id: str = "default", limit: int = 50, session_id: str | None = None,
        include_archived: bool = False,
    ) -> list[Memory]:
        archive_clause = "" if include_archived else "AND archived = 0"
        if session_id:
            rows = self._conn.execute(
                f"""SELECT * FROM memories
                WHERE user_id = ? AND session_id = ? {archive_clause}
                ORDER BY created_at DESC LIMIT ?""",
                (user_id, session_id, limit),
            ).fetchall()
        else:
            rows = self._conn.execute(
                f"""SELECT * FROM memories
                WHERE user_id = ? {archive_clause}
                ORDER BY created_at DESC LIMIT ?""",
                (user_id, limit),
            ).fetchall()
        return [self._row_to_memory(r) for r in rows]

    def search_by_keywords(
        self, keywords: list[str], user_id: str = "default", limit: int = 50,
        include_archived: bool = False,
        memory_type: MemoryType | None = None,
    ) -> list[tuple[Memory, float]]:
        """Search using the keyword inverted index. Returns (memory, relevance)."""
        if not keywords:
            return []

        archive_clause = "" if include_archived else "AND m.archived = 0"
        type_clause = ""
        type_params: tuple = ()
        if memory_type is not None:
            type_clause = "AND m.memory_type = ?"
            type_params = (memory_type.name,)
        placeholders = ",".join("?" * len(keywords))
        rows = self._conn.execute(
            f"""SELECT m.*, SUM(k.weight) as kw_score
            FROM keywords k
            JOIN memories m ON k.memory_id = m.id
            WHERE k.keyword IN ({placeholders}) AND m.user_id = ? {archive_clause} {type_clause}
            GROUP BY m.id
            ORDER BY kw_score DESC
            LIMIT ?""",
            (*keywords, user_id, *type_params, limit),
        ).fetchall()

        results = []
        for row in rows:
            mem = self._row_to_memory(row)
            score = float(row["kw_score"]) / len(keywords)  # Normalize
            results.append((mem, min(score, 1.0)))
        return results

    def get_all_embeddings(
        self, user_id: str = "default", memory_type: MemoryType | None = None,
        include_archived: bool = False,
    ) -> list[tuple[str, list[float]]]:
        """Get all memory IDs and their embeddings for vector search.

        Uses an in-memory cache to avoid repeated SQLite loads and
        struct unpacking on every recall. When the total embedding count
        exceeds max_cache_embeddings, the cache holds a partial set and
        the rest are streamed from DB in batches — keeping RAM bounded
        while still searching all embeddings.

        By default excludes archived memories — they shouldn't pollute
        normal recall. Pass include_archived=True for deep searches.
        """
        with self._emb_lock:
            self._ensure_emb_cache()

            if self._emb_cache_complete:
                # Fast path: entire corpus is cached
                results = []
                for mid, emb in self._emb_cache.items():
                    u, mt = self._emb_meta[mid]
                    if u != user_id:
                        continue
                    if memory_type is not None and mt != memory_type.name:
                        continue
                    if not include_archived and self._emb_archived.get(mid, False):
                        continue
                    results.append((mid, emb))
                return results

        # Slow path: cache is partial — stream from DB with filtering
        # This avoids holding all embeddings in memory at once
        conditions = ["embedding IS NOT NULL", "user_id = ?"]
        params: list = [user_id]

        if memory_type is not None:
            conditions.append("memory_type = ?")
            params.append(memory_type.name)

        if not include_archived:
            conditions.append("archived = 0")

        query = (
            "SELECT id, embedding FROM memories WHERE "
            + " AND ".join(conditions)
        )

        results = []
        rows = self._conn.execute(query, params).fetchall()
        with self._emb_lock:
            for row in rows:
                if row["embedding"]:
                    mid = row["id"]
                    if self._emb_cache is not None and mid in self._emb_cache:
                        emb = self._emb_cache[mid]
                    else:
                        emb = _unpack_embedding(row["embedding"])
                    results.append((mid, emb))

        return results

    def search_by_vector(
        self,
        query_embedding: list[float],
        user_id: str = "default",
        memory_type: MemoryType | None = None,
        limit: int = 20,
        threshold: float = 0.1,
        include_archived: bool = False,
    ) -> list[tuple[str, float]]:
        """Search using the IVF vector index. Returns (id, similarity).

        The IVF index is built once per (user_id, include_archived) key
        with ALL memory types. Type filtering happens post-index via the
        filtered embeddings dict. This avoids rebuilding the index when
        recall() searches episodic then semantic types in sequence.
        """
        with self._emb_lock:
            self._ensure_emb_cache()
            cache_complete = self._emb_cache_complete

        if not cache_complete:
            # The embedding cache (and therefore the IVF index built from it)
            # holds only a subset of this backend's embeddings — the most
            # recently accessed max_cache_embeddings. An IVF search would
            # silently miss every uncached embedding, so older memories would
            # become vector-unsearchable. This is reachable in the default
            # config (max_cache_embeddings=5000 < max_memories_per_user=10000).
            # Fall back to a complete linear scan; get_all_embeddings() streams
            # the uncached remainder from DB. O(n) but bounded, and only when a
            # single backend exceeds the cache cap.
            scored: list[tuple[str, float]] = []
            for mid, emb in self.get_all_embeddings(
                user_id=user_id, memory_type=memory_type,
                include_archived=include_archived,
            ):
                sim = sum(a * b for a, b in zip(query_embedding, emb))
                if sim > threshold:
                    scored.append((mid, sim))
            scored.sort(key=lambda x: x[1], reverse=True)
            return scored[:limit]

        with self._emb_lock:
            self._ensure_vector_index(user_id, include_archived)

            filtered: dict[str, list[float]] = {}
            for mid, emb in self._emb_cache.items():
                u, mt = self._emb_meta[mid]
                if u != user_id:
                    continue
                if memory_type is not None and mt != memory_type.name:
                    continue
                if not include_archived and self._emb_archived.get(mid, False):
                    continue
                filtered[mid] = emb

        return self._vector_index.search(
            query_embedding, filtered, limit=limit, threshold=threshold,
        )

    def invalidate_vector_index(self) -> None:
        """Force the IVF index to rebuild on the next vector search.

        Call this after bulk-changing embeddings (e.g. re_embed_all). The
        index's centroids and cell assignments are derived from the embedding
        vectors; when every vector changes, the stale index probes the wrong
        cells and silently misses matches (only visible at >=50 memories, where
        the IVF uses multiple cells). Invalidation is cheap — the rebuild from
        the now-current embedding cache happens lazily on the next search.
        """
        with self._emb_lock:
            self._vector_index.invalidate()

    def _ensure_vector_index(
        self,
        user_id: str,
        include_archived: bool,
    ) -> None:
        """Build or rebuild the IVF index when needed.

        Indexes ALL memory types for the user so the index doesn't
        need to be rebuilt when switching between type-specific searches.
        """
        key = (user_id, include_archived)
        if (self._vector_index._built
                and not self._vector_index.needs_rebuild
                and self._vector_index_key == key):
            return
        items = []
        if self._emb_cache:
            for mid, emb in self._emb_cache.items():
                u, mt = self._emb_meta.get(mid, ("", ""))
                if u != user_id:
                    continue
                if not include_archived and self._emb_archived.get(mid, False):
                    continue
                items.append((mid, emb))
        self._vector_index.build(items)
        self._vector_index_key = key

    def search_by_tags(
        self,
        tags: list[str],
        user_id: str = "default",
        limit: int = 50,
        include_archived: bool = False,
    ) -> list[Memory]:
        """Search memories that contain ALL specified tags.

        Uses the keyword index to find candidate memories that match at
        least one tag, then filters in Python for the ALL-match condition.
        Much faster than scanning the full table.
        """
        if not tags:
            return []
        archive_clause = "" if include_archived else "AND m.archived = 0"
        tag_count = len(tags)
        placeholders = ",".join("?" * tag_count)
        # Find memories that have ALL the requested tags via keyword index
        rows = self._conn.execute(
            f"""SELECT m.* FROM memories m
            JOIN (
                SELECT memory_id FROM keywords
                WHERE keyword IN ({placeholders})
                GROUP BY memory_id
                HAVING COUNT(DISTINCT keyword) = ?
            ) k ON m.id = k.memory_id
            WHERE m.user_id = ? {archive_clause}
            ORDER BY m.created_at DESC
            LIMIT ?""",
            (*tags, tag_count, user_id, limit * 3),
        ).fetchall()

        tag_set = set(tags)
        results = []
        for row in rows:
            mem = self._row_to_memory(row)
            if tag_set <= mem.tags:
                results.append(mem)
                if len(results) >= limit:
                    break
        return results

    def count_memories(
        self, user_id: str = "default", include_archived: bool = False,
    ) -> dict[str, int]:
        """Count memories by type."""
        archive_clause = "" if include_archived else "AND archived = 0"
        rows = self._conn.execute(
            f"""SELECT memory_type, COUNT(*) as cnt FROM memories
            WHERE user_id = ? {archive_clause} GROUP BY memory_type""",
            (user_id,),
        ).fetchall()
        return {row["memory_type"]: row["cnt"] for row in rows}

    def count_total(self, user_id: str = "default", include_archived: bool = False) -> int:
        """Total memory count for a user."""
        archive_clause = "" if include_archived else "AND archived = 0"
        row = self._conn.execute(
            f"SELECT COUNT(*) as cnt FROM memories WHERE user_id = ? {archive_clause}",
            (user_id,),
        ).fetchone()
        return row["cnt"]

    # === Temporal Search ===

    def search_by_time_window(
        self,
        user_id: str = "default",
        start_time: float | None = None,
        end_time: float | None = None,
        limit: int = 50,
        include_archived: bool = False,
        memory_type: MemoryType | None = None,
    ) -> list[Memory]:
        """Search memories within a time window.

        Supports queries like:
        - "What did we talk about last week?" → start=7d ago, end=now
        - "Our first conversation" → start=earliest, limit=10
        - "On Christmas" → start=Dec 25 00:00, end=Dec 25 23:59
        """
        conditions = ["user_id = ?"]
        params: list = [user_id]

        if not include_archived:
            conditions.append("archived = 0")

        if start_time is not None:
            conditions.append("created_at >= ?")
            params.append(start_time)
        if end_time is not None:
            conditions.append("created_at <= ?")
            params.append(end_time)
        if memory_type is not None:
            conditions.append("memory_type = ?")
            params.append(memory_type.name)

        params.append(limit)
        query = f"""SELECT * FROM memories
            WHERE {' AND '.join(conditions)}
            ORDER BY created_at DESC LIMIT ?"""

        rows = self._conn.execute(query, params).fetchall()
        return [self._row_to_memory(r) for r in rows]

    def get_session_history(
        self, user_id: str = "default", limit: int = 50,
    ) -> list[dict]:
        """Get a list of past sessions with timestamps and memory counts.

        Returns chronological list of sessions the user has had,
        enabling "What did we talk about last time?" type queries.
        """
        rows = self._conn.execute(
            """SELECT session_id,
                      MIN(created_at) as started_at,
                      MAX(created_at) as ended_at,
                      COUNT(*) as memory_count
            FROM memories
            WHERE user_id = ? AND session_id != ''
            GROUP BY session_id
            ORDER BY started_at DESC
            LIMIT ?""",
            (user_id, limit),
        ).fetchall()

        return [
            {
                "session_id": row["session_id"],
                "started_at": row["started_at"],
                "ended_at": row["ended_at"],
                "memory_count": row["memory_count"],
            }
            for row in rows
        ]

    def get_memories_by_session(
        self, session_id: str, user_id: str = "default",
    ) -> list[Memory]:
        """Get all memories from a specific session."""
        rows = self._conn.execute(
            """SELECT * FROM memories
            WHERE session_id = ? AND user_id = ?
            ORDER BY created_at ASC""",
            (session_id, user_id),
        ).fetchall()
        return [self._row_to_memory(r) for r in rows]

    # === Associations ===

    def store_association(self, assoc: Association) -> None:
        """Store an association, using upsert to prevent duplicates.

        If an association between the same (source, target, type) already
        exists, keeps the higher strength value.
        """
        conn = self._conn
        conn.execute(
            """INSERT INTO associations
            (id, source_id, target_id, association_type, strength, created_at, metadata)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(source_id, target_id, association_type) DO UPDATE SET
                strength = MAX(associations.strength, excluded.strength),
                metadata = excluded.metadata""",
            (
                assoc.id, assoc.source_id, assoc.target_id,
                assoc.association_type.name, assoc.strength,
                assoc.created_at, json.dumps(assoc.metadata),
            ),
        )
        conn.commit()

    def store_associations_batch(self, assocs: list[Association]) -> None:
        """Store multiple associations in a single transaction."""
        if not assocs:
            return
        conn = self._conn
        conn.execute("BEGIN")
        try:
            for assoc in assocs:
                conn.execute(
                    """INSERT INTO associations
                    (id, source_id, target_id, association_type, strength, created_at, metadata)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(source_id, target_id, association_type) DO UPDATE SET
                        strength = MAX(associations.strength, excluded.strength),
                        metadata = excluded.metadata""",
                    (
                        assoc.id, assoc.source_id, assoc.target_id,
                        assoc.association_type.name, assoc.strength,
                        assoc.created_at, json.dumps(assoc.metadata),
                    ),
                )
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    def get_associations(self, memory_id: str) -> list[Association]:
        """Get all associations where memory_id is either source or target."""
        rows = self._conn.execute(
            """SELECT * FROM associations
            WHERE source_id = ? OR target_id = ?""",
            (memory_id, memory_id),
        ).fetchall()
        return [self._row_to_association(r) for r in rows]

    def get_associations_batch(self, memory_ids: list[str]) -> dict[str, list[Association]]:
        """Get all associations for multiple memory IDs in a single query.

        Returns a dict mapping each memory_id to its list of associations
        (where the memory is either source or target). Significantly faster
        than calling get_associations() per ID during graph traversal.
        """
        if not memory_ids:
            return {}

        placeholders = ",".join("?" * len(memory_ids))
        rows = self._conn.execute(
            f"""SELECT * FROM associations
            WHERE source_id IN ({placeholders}) OR target_id IN ({placeholders})""",
            (*memory_ids, *memory_ids),
        ).fetchall()

        result: dict[str, list[Association]] = {mid: [] for mid in memory_ids}
        for row in rows:
            assoc = self._row_to_association(row)
            if assoc.source_id in result:
                result[assoc.source_id].append(assoc)
            if assoc.target_id in result and assoc.target_id != assoc.source_id:
                result[assoc.target_id].append(assoc)
        return result

    def get_outgoing_associations(self, memory_id: str) -> list[Association]:
        rows = self._conn.execute(
            "SELECT * FROM associations WHERE source_id = ? ORDER BY strength DESC",
            (memory_id,),
        ).fetchall()
        return [self._row_to_association(r) for r in rows]

    def delete_association(self, assoc_id: str) -> None:
        """Delete a single association by ID."""
        self._conn.execute("DELETE FROM associations WHERE id = ?", (assoc_id,))
        self._conn.commit()

    def delete_associations_batch(self, assoc_ids: list[str]) -> int:
        """Delete multiple associations in a single transaction."""
        if not assoc_ids:
            return 0
        conn = self._conn
        placeholders = ",".join("?" * len(assoc_ids))
        cursor = conn.execute(
            f"DELETE FROM associations WHERE id IN ({placeholders})",
            assoc_ids,
        )
        conn.commit()
        return cursor.rowcount

    def delete_weak_associations(
        self, min_strength: float = 0.05, user_id: str | None = None,
    ) -> int:
        """Prune weak associations. Returns count of deleted.

        When user_id is provided, only prunes associations connected to
        that user's memories. Without it, prunes globally (single-user mode).
        """
        if user_id is not None:
            cursor = self._conn.execute(
                """DELETE FROM associations WHERE strength < ?
                AND id IN (
                    SELECT a.id FROM associations a
                    JOIN memories m ON a.source_id = m.id
                    WHERE m.user_id = ?
                    UNION
                    SELECT a.id FROM associations a
                    JOIN memories m ON a.target_id = m.id
                    WHERE m.user_id = ?
                )""",
                (min_strength, user_id, user_id),
            )
        else:
            cursor = self._conn.execute(
                "DELETE FROM associations WHERE strength < ?", (min_strength,)
            )
        self._conn.commit()
        return cursor.rowcount

    def get_all_associations_for_user(self, user_id: str = "default") -> list[Association]:
        """Get all associations connected to a user's memories."""
        rows = self._conn.execute(
            """SELECT a.* FROM associations a
            JOIN memories m ON a.source_id = m.id
            WHERE m.user_id = ?
            UNION
            SELECT a.* FROM associations a
            JOIN memories m ON a.target_id = m.id
            WHERE m.user_id = ?""",
            (user_id, user_id),
        ).fetchall()
        return [self._row_to_association(r) for r in rows]

    def decay_associations_by_type(
        self, decay_rates: dict[str, float], user_id: str = "default",
    ) -> None:
        """Decay association strengths in-place via SQL.

        Much faster than loading all associations into Python — a single
        UPDATE per association type, no deserialization needed.
        Matches associations where either source_id or target_id belongs
        to the user, consistent with get_all_associations_for_user().
        """
        conn = self._conn
        for assoc_type, rate in decay_rates.items():
            conn.execute(
                """UPDATE associations SET strength = strength * ?
                WHERE association_type = ?
                AND id IN (
                    SELECT a.id FROM associations a
                    JOIN memories m ON a.source_id = m.id
                    WHERE m.user_id = ?
                    UNION
                    SELECT a.id FROM associations a
                    JOIN memories m ON a.target_id = m.id
                    WHERE m.user_id = ?
                )""",
                (rate, assoc_type, user_id, user_id),
            )
        conn.commit()

    def update_associations_batch(self, associations: list[Association]) -> None:
        """Update strength and metadata for multiple associations."""
        if not associations:
            return
        conn = self._conn
        conn.execute("BEGIN")
        try:
            for assoc in associations:
                conn.execute(
                    "UPDATE associations SET strength = ?, metadata = ? WHERE id = ?",
                    (assoc.strength, json.dumps(assoc.metadata), assoc.id),
                )
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    def prune_dead_memories(
        self, min_strength: float = 0.01, user_id: str | None = None,
    ) -> int:
        """Remove memories whose computed strength has decayed below threshold.

        Uses a two-phase approach: SQL pre-filters candidates with a
        generous base_strength cutoff, then Python computes the full
        ACT-R strength (decay + reinforcement + recency + emotion) to
        avoid false positives from base_strength alone.
        """
        if user_id is not None:
            rows = self._conn.execute(
                """SELECT * FROM memories
                WHERE base_strength < ? AND created_at < ? AND user_id = ?""",
                (0.5, time.time() - 86400, user_id),
            ).fetchall()
        else:
            rows = self._conn.execute(
                """SELECT * FROM memories
                WHERE base_strength < ? AND created_at < ?""",
                (0.5, time.time() - 86400),
            ).fetchall()

        to_delete = []
        for row in rows:
            mem = self._row_to_memory(row)
            if mem.current_strength < min_strength:
                to_delete.append(mem.id)

        if not to_delete:
            return 0

        deleted = self.delete_memories_batch(to_delete)
        return deleted

    # === Embedder State Persistence ===

    def save_embedder_state(self, state: dict[str, Any]) -> None:
        """Persist embedder IDF statistics to survive restarts."""
        self._conn.execute(
            "INSERT OR REPLACE INTO embedder_state (key, value) VALUES (?, ?)",
            ("idf_state", json.dumps(state)),
        )
        self._conn.commit()

    def load_embedder_state(self) -> dict[str, Any] | None:
        """Load persisted embedder IDF statistics."""
        row = self._conn.execute(
            "SELECT value FROM embedder_state WHERE key = ?", ("idf_state",)
        ).fetchone()
        if row:
            return json.loads(row["value"])
        return None

    def save_component_state(self, component: str, state: dict[str, Any]) -> None:
        """Persist arbitrary component state (reuses embedder_state table)."""
        self._conn.execute(
            "INSERT OR REPLACE INTO embedder_state (key, value) VALUES (?, ?)",
            (f"component:{component}", json.dumps(state)),
        )
        self._conn.commit()

    def load_component_state(self, component: str) -> dict[str, Any] | None:
        """Load persisted component state."""
        row = self._conn.execute(
            "SELECT value FROM embedder_state WHERE key = ?",
            (f"component:{component}",),
        ).fetchone()
        if row:
            return json.loads(row["value"])
        return None

    # === Embedding Cache ===

    def _ensure_emb_cache(self) -> None:
        """Lazily populate the embedding cache on first vector search.

        If total embeddings fit within max_cache_embeddings, loads all of
        them (cache_complete=True). Otherwise, loads only the most recently
        accessed ones up to the limit. get_all_embeddings() streams the
        rest from DB when the cache is incomplete.
        """
        if self._emb_cache is not None:
            return

        self._emb_cache = {}
        self._emb_meta = {}
        self._emb_archived = {}

        # Count total embeddings to decide strategy
        count_row = self._conn.execute(
            "SELECT COUNT(*) as cnt FROM memories WHERE embedding IS NOT NULL"
        ).fetchone()
        total = count_row["cnt"] if count_row else 0

        if total <= self.max_cache_embeddings:
            # Small enough — load everything (fast path)
            rows = self._conn.execute(
                "SELECT id, embedding, user_id, memory_type, archived "
                "FROM memories WHERE embedding IS NOT NULL"
            ).fetchall()
            for row in rows:
                if row["embedding"]:
                    self._emb_cache[row["id"]] = _unpack_embedding(row["embedding"])
                    self._emb_meta[row["id"]] = (row["user_id"], row["memory_type"])
                    self._emb_archived[row["id"]] = bool(row["archived"])
            self._emb_cache_complete = True
        else:
            # Too many — cache only the most recently accessed
            rows = self._conn.execute(
                "SELECT id, embedding, user_id, memory_type, archived "
                "FROM memories WHERE embedding IS NOT NULL "
                "ORDER BY last_accessed DESC LIMIT ?",
                (self.max_cache_embeddings,),
            ).fetchall()
            for row in rows:
                if row["embedding"]:
                    self._emb_cache[row["id"]] = _unpack_embedding(row["embedding"])
                    self._emb_meta[row["id"]] = (row["user_id"], row["memory_type"])
                    self._emb_archived[row["id"]] = bool(row["archived"])
            self._emb_cache_complete = False

    # === Internal ===

    def refresh_memory_keywords(self, memory_id: str, keywords: list[str]) -> None:
        """Replace the keyword index for a memory after content changes.

        Accepts plain strings or (keyword, weight) tuples.
        """
        if not keywords:
            return
        conn = self._conn
        conn.execute("DELETE FROM keywords WHERE memory_id = ?", (memory_id,))
        seen: set[str] = set()
        rows = []
        for entry in keywords:
            if isinstance(entry, tuple):
                kw, weight = entry
            else:
                kw, weight = entry, 1.0
            if kw not in seen:
                seen.add(kw)
                rows.append((memory_id, kw, weight))
        conn.executemany(
            "INSERT INTO keywords (memory_id, keyword, weight) VALUES (?, ?, ?)",
            rows,
        )
        conn.commit()

    def _row_to_memory(self, row: sqlite3.Row) -> Memory:
        embedding = None
        if row["embedding"]:
            # Use cache if available to avoid redundant unpacking
            if self._emb_cache is not None and row["id"] in self._emb_cache:
                embedding = self._emb_cache[row["id"]]
            else:
                embedding = _unpack_embedding(row["embedding"])

        return Memory(
            id=row["id"],
            content=row["content"],
            summary=row["summary"] or "",
            memory_type=MemoryType[row["memory_type"]],
            created_at=row["created_at"],
            last_accessed=row["last_accessed"],
            base_strength=row["base_strength"],
            access_count=row["access_count"],
            decay_rate=row["decay_rate"],
            reinforcement_bonus=row["reinforcement_bonus"],
            emotion=EmotionalState(
                valence=row["emotion_valence"],
                arousal=row["emotion_arousal"],
                tone=EmotionalTone(row["emotion_tone"]),
            ),
            embedding=embedding,
            session_id=row["session_id"],
            user_id=row["user_id"],
            metadata=json.loads(row["metadata"]) if row["metadata"] else {},
            tags=set(json.loads(row["tags"])) if row["tags"] else set(),
        )

    def _row_to_association(self, row: sqlite3.Row) -> Association:
        return Association(
            id=row["id"],
            source_id=row["source_id"],
            target_id=row["target_id"],
            association_type=AssociationType[row["association_type"]],
            strength=row["strength"],
            created_at=row["created_at"],
            metadata=json.loads(row["metadata"]) if row["metadata"] else {},
        )

    # === Archival & Budget ===

    def archive_memories(self, memory_ids: list[str]) -> int:
        """Move memories to archived state.

        Archived memories are excluded from normal searches but kept on
        disk for deep recall or data recovery. Much safer than deletion.
        """
        if not memory_ids:
            return 0
        conn = self._conn
        placeholders = ",".join("?" * len(memory_ids))
        cursor = conn.execute(
            f"UPDATE memories SET archived = 1 WHERE id IN ({placeholders})",
            memory_ids,
        )
        conn.commit()

        # Sync cache
        with self._emb_lock:
            if self._emb_archived is not None:
                for mid in memory_ids:
                    if mid in self._emb_archived:
                        self._emb_archived[mid] = True

        return cursor.rowcount

    def unarchive_memories(self, memory_ids: list[str]) -> int:
        """Restore archived memories to active state."""
        if not memory_ids:
            return 0
        conn = self._conn
        placeholders = ",".join("?" * len(memory_ids))
        cursor = conn.execute(
            f"UPDATE memories SET archived = 0 WHERE id IN ({placeholders})",
            memory_ids,
        )
        conn.commit()

        with self._emb_lock:
            if self._emb_archived is not None:
                for mid in memory_ids:
                    if mid in self._emb_archived:
                        self._emb_archived[mid] = False

        return cursor.rowcount

    def archive_weak_memories(
        self,
        user_id: str = "default",
        max_strength: float = 0.15,
        min_age_days: float = 30,
        consolidated_only: bool = True,
        limit: int = 500,
    ) -> int:
        """Archive old, weak memories that have already been consolidated.

        Uses computed current_strength (not just base_strength) so that
        frequently accessed or emotionally significant memories survive
        even if their base_strength is low.
        """
        cutoff = time.time() - (min_age_days * 86400)

        conditions = [
            "user_id = ?",
            "archived = 0",
            "created_at < ?",
        ]
        params: list = [user_id, cutoff]

        if consolidated_only:
            conditions.append("json_extract(metadata, '$.consolidated') = 1")

        query = f"""
            SELECT * FROM memories
            WHERE {' AND '.join(conditions)}
            ORDER BY base_strength ASC
            LIMIT ?
        """
        params.append(limit * 2)

        rows = self._conn.execute(query, params).fetchall()

        to_archive = []
        for row in rows:
            mem = self._row_to_memory(row)
            if mem.current_strength < max_strength:
                to_archive.append(mem.id)
                if len(to_archive) >= limit:
                    break

        return self.archive_memories(to_archive)

    def enforce_memory_budget(
        self, user_id: str = "default", max_memories: int = 10_000,
    ) -> int:
        """Archive weakest memories when count exceeds the budget.

        Uses two-phase approach: SQL pre-filters candidates by base_strength,
        then Python computes full ACT-R strength to avoid archiving memories
        that are frequently accessed or emotionally significant.

        Returns number of memories archived.
        """
        active_count = self.count_total(user_id=user_id, include_archived=False)
        if active_count <= max_memories:
            return 0

        overflow = active_count - max_memories
        # Fetch more candidates than needed — some will survive the
        # computed-strength check
        rows = self._conn.execute(
            """SELECT * FROM memories
            WHERE user_id = ? AND archived = 0
            ORDER BY base_strength ASC, last_accessed ASC
            LIMIT ?""",
            (user_id, overflow * 3),
        ).fetchall()

        scored = []
        for row in rows:
            mem = self._row_to_memory(row)
            scored.append((mem.id, mem.current_strength))

        scored.sort(key=lambda x: x[1])
        ids = [mid for mid, _ in scored[:overflow]]
        return self.archive_memories(ids)

    def get_growth_stats(self, user_id: str = "default") -> dict[str, Any]:
        """Get detailed growth statistics for monitoring.

        Returns metrics useful for capacity planning:
        - Active vs archived memory counts
        - Memory count by type
        - Association count
        - Keyword index size
        - Oldest and newest memory timestamps
        - Average strength
        """
        conn = self._conn

        active = self.count_total(user_id, include_archived=False)
        archived = conn.execute(
            "SELECT COUNT(*) as cnt FROM memories WHERE user_id = ? AND archived = 1",
            (user_id,),
        ).fetchone()["cnt"]

        by_type = self.count_memories(user_id, include_archived=True)

        assoc_count = conn.execute(
            """SELECT COUNT(*) as cnt FROM (
                SELECT a.id FROM associations a
                JOIN memories m ON a.source_id = m.id
                WHERE m.user_id = ?
                UNION
                SELECT a.id FROM associations a
                JOIN memories m ON a.target_id = m.id
                WHERE m.user_id = ?
            )""",
            (user_id, user_id),
        ).fetchone()["cnt"]

        keyword_count = conn.execute(
            """SELECT COUNT(*) as cnt FROM keywords k
            JOIN memories m ON k.memory_id = m.id
            WHERE m.user_id = ?""",
            (user_id,),
        ).fetchone()["cnt"]

        time_range = conn.execute(
            """SELECT MIN(created_at) as oldest, MAX(created_at) as newest
            FROM memories WHERE user_id = ?""",
            (user_id,),
        ).fetchone()

        avg_row = conn.execute(
            """SELECT AVG(base_strength) as avg_str
            FROM memories WHERE user_id = ? AND archived = 0""",
            (user_id,),
        ).fetchone()
        avg_strength = avg_row["avg_str"] if avg_row else None

        return {
            "active_memories": active,
            "archived_memories": archived,
            "total_memories": active + archived,
            "by_type": by_type,
            "associations": assoc_count,
            "keywords": keyword_count,
            "oldest_memory": time_range["oldest"] if time_range else None,
            "newest_memory": time_range["newest"] if time_range else None,
            "avg_active_strength": round(avg_strength or 0, 4),
        }

    def close(self) -> None:
        with self._conn_list_lock:
            for conn in self._all_conns:
                try:
                    conn.close()
                except Exception:
                    pass
            self._all_conns.clear()
        if hasattr(self._local, "conn"):
            self._local.conn = None
