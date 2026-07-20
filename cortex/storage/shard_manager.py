"""
Per-User Database Sharding

The single most important scaling decision for a multi-user system.

Instead of dumping all users into one SQLite file:
- Each user gets their own database file
- Vector search only scans that user's memories (not millions across all users)
- No write contention between users (SQLite is single-writer)
- Embedding cache stays small (~1-5 MB per user, not gigabytes)
- Deleting a user's data = deleting one file
- Backup/restore per user is trivial

Uses an LRU connection pool to avoid keeping thousands of DBs open.
Idle connections are closed automatically.

Layout on disk:
    {data_dir}/
        {user_id_1}/cortex.db
        {user_id_2}/cortex.db
        ...
"""

from __future__ import annotations

import hashlib
import time
import threading
from collections import OrderedDict
from pathlib import Path

from .sqlite_backend import SQLiteBackend


class ShardManager:
    """Manages per-user SQLite database files with an LRU connection pool.

    Typical usage:
        manager = ShardManager(data_dir="./cortex_data")
        backend = manager.get_backend("user_alice")
        # backend is a full SQLiteBackend scoped to Alice's data only
    """

    def __init__(
        self,
        data_dir: str | Path,
        max_open: int = 50,
        wal_mode: bool = True,
        idle_timeout: float = 300.0,
        max_cache_embeddings: int = 5000,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.max_open = max_open
        self.wal_mode = wal_mode
        self.idle_timeout = idle_timeout
        self.max_cache_embeddings = max_cache_embeddings

        # LRU pool: OrderedDict gives O(1) move-to-end and pop-oldest
        self._pool: OrderedDict[str, _ShardEntry] = OrderedDict()
        self._lock = threading.Lock()

    def get_backend(self, user_id: str) -> SQLiteBackend:
        """Get (or create) the SQLiteBackend for a user.

        Moves the user to the front of the LRU pool.
        Evicts least-recently-used connections if pool is full.
        """
        if not user_id or not user_id.strip():
            raise ValueError("user_id must be a non-empty string")
        if len(user_id) > 256:
            raise ValueError("user_id exceeds maximum length of 256 characters")
        with self._lock:
            if user_id in self._pool:
                self._pool.move_to_end(user_id)
                entry = self._pool[user_id]
                entry.last_accessed = time.time()
                return entry.backend

            # Evict oldest if pool is full
            while len(self._pool) >= self.max_open:
                self._evict_oldest()

            # Create new backend for this user
            db_path = self._user_db_path(user_id)
            db_path.parent.mkdir(parents=True, exist_ok=True)
            backend = SQLiteBackend(
                db_path=str(db_path),
                wal_mode=self.wal_mode,
                max_cache_embeddings=self.max_cache_embeddings,
            )

            # Store original user_id for reverse lookup in list_users()
            uid_file = db_path.parent / ".user_id"
            if not uid_file.exists():
                uid_file.write_text(user_id, encoding="utf-8")

            self._pool[user_id] = _ShardEntry(
                backend=backend,
                last_accessed=time.time(),
            )
            return backend

    def close_user(self, user_id: str) -> None:
        """Close a specific user's database connection."""
        with self._lock:
            entry = self._pool.pop(user_id, None)
            if entry:
                entry.backend.close()

    def delete_user_data(self, user_id: str) -> None:
        """Delete ALL data for a user. Closes connection and removes DB files.

        This is irreversible. The user's entire memory is gone.
        """
        self.close_user(user_id)
        db_path = self._user_db_path(user_id)

        # Remove DB file, WAL/SHM journal files, and user_id metadata
        for path in [db_path, db_path.parent / "cortex.db-wal", db_path.parent / "cortex.db-shm", db_path.parent / ".user_id"]:
            if path.exists():
                path.unlink()

        # Remove user directory if now empty
        user_dir = db_path.parent
        if user_dir.exists() and not any(user_dir.iterdir()):
            user_dir.rmdir()

    def list_users(self) -> list[str]:
        """List all user IDs that have stored data on disk.

        Reads the original user_id from the .user_id metadata file
        stored alongside each cortex.db. Falls back to the directory
        name for shards created before this feature existed.

        Tolerates concurrent delete_user_data(): if a shard disappears
        mid-scan, it's skipped rather than raising FileNotFoundError.
        """
        users = []
        if not self.data_dir.exists():
            return users
        try:
            children = sorted(self.data_dir.iterdir())
        except FileNotFoundError:
            return users
        for child in children:
            try:
                if not (child.is_dir() and (child / "cortex.db").exists()):
                    continue
                uid_file = child / ".user_id"
                if uid_file.exists():
                    users.append(uid_file.read_text(encoding="utf-8").strip())
                else:
                    users.append(child.name)
            except (FileNotFoundError, OSError):
                # Shard was deleted between iterdir() and our read.
                continue
        return users

    def active_user_ids(self) -> set[str]:
        """Return the set of user_ids with currently open connections."""
        with self._lock:
            return set(self._pool.keys())

    def close_idle(self) -> int:
        """Close connections idle longer than idle_timeout. Returns count closed."""
        now = time.time()
        closed = 0
        with self._lock:
            to_close = [
                uid for uid, entry in self._pool.items()
                if now - entry.last_accessed > self.idle_timeout
            ]
            for uid in to_close:
                self._pool[uid].backend.close()
                del self._pool[uid]
                closed += 1
        return closed

    def close_all(self) -> None:
        """Close every open connection. Call on shutdown."""
        with self._lock:
            for entry in self._pool.values():
                entry.backend.close()
            self._pool.clear()

    def disk_usage(self) -> dict[str, int]:
        """Get disk usage in bytes per user.

        Useful for monitoring growth and planning capacity.
        Uses the original user_id from .user_id metadata when available.
        """
        usage: dict[str, int] = {}
        if not self.data_dir.exists():
            return usage
        try:
            children = list(self.data_dir.iterdir())
        except FileNotFoundError:
            return usage
        for child in children:
            try:
                if not child.is_dir():
                    continue
                db_file = child / "cortex.db"
                if not db_file.exists():
                    continue
                total = db_file.stat().st_size
                wal_file = child / "cortex.db-wal"
                if wal_file.exists():
                    total += wal_file.stat().st_size
                uid_file = child / ".user_id"
                if uid_file.exists():
                    key = uid_file.read_text(encoding="utf-8").strip()
                else:
                    key = child.name
                usage[key] = total
            except (FileNotFoundError, OSError):
                # Shard was deleted mid-scan; skip.
                continue
        return usage

    # === Internal ===

    def _user_db_path(self, user_id: str) -> Path:
        """Filesystem path for a user's database.

        Sanitizes the user_id for filesystem safety and appends a short
        hash suffix to prevent collisions when different characters map
        to the same sanitized form (e.g. "user.1" vs "user_1").
        """
        safe_chars = "".join(
            c if c.isalnum() or c in "-_" else "_" for c in user_id
        )
        uid_hash = hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:8]
        safe_id = f"{safe_chars}_{uid_hash}"
        return self.data_dir / safe_id / "cortex.db"

    def _evict_oldest(self) -> None:
        """Close and remove the least-recently-used connection."""
        if self._pool:
            _, entry = self._pool.popitem(last=False)
            entry.backend.close()

    @property
    def open_count(self) -> int:
        """Number of currently open database connections."""
        return len(self._pool)

    def __del__(self) -> None:
        self.close_all()


class _ShardEntry:
    """Internal: tracks a backend and when it was last touched."""
    __slots__ = ("backend", "last_accessed")

    def __init__(self, backend: SQLiteBackend, last_accessed: float) -> None:
        self.backend = backend
        self.last_accessed = last_accessed
