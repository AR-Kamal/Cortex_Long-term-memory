"""Multi-user concurrent stress scenario.

Spawns N worker threads, each driving a distinct user_id through
CortexManager. Validates that shard isolation + shared embedder/NER
hold under concurrent load. Doubles as the concurrency smoke test
SESSION_STATUS flags as missing.
"""

from __future__ import annotations

import shutil
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from cortex import CortexManager, CortexConfig
from cortex.config import EmbeddingConfig

from .harness import Result
from .scenarios import _MESSAGES, _QUERIES


def bench_concurrent_users(
    n_users: int = 8,
    ops_per_user: int = 20,
    embedder_type: str = "builtin",
) -> Result:
    """Each user stores ops_per_user messages then runs recall."""
    tmp = tempfile.mkdtemp(prefix="cortex_bench_concurrent_")
    cfg = CortexConfig(
        embedding=EmbeddingConfig(embedder_type=embedder_type),
        data_dir=tmp,
    )
    mgr = CortexManager(cfg)
    errors: list[str] = []
    err_lock = threading.Lock()

    def worker(uid: str) -> float:
        t0 = time.perf_counter()
        try:
            eng = mgr.get_engine(uid)
            eng.start_session()
            for i in range(ops_per_user):
                eng.store_message("user", _MESSAGES[i % len(_MESSAGES)])
            for q in _QUERIES[:3]:
                eng.recall(q)
            eng.end_session()
        except Exception as e:
            with err_lock:
                errors.append(f"{uid}: {type(e).__name__}: {e}")
        return (time.perf_counter() - t0) * 1000.0

    samples: list[float] = []
    try:
        with ThreadPoolExecutor(max_workers=n_users) as pool:
            futs = [pool.submit(worker, f"user_{i}") for i in range(n_users)]
            for f in as_completed(futs):
                samples.append(f.result())

        # Sanity: each user's data is isolated.
        users = sorted(mgr.list_users())
        expected = sorted(f"user_{i}" for i in range(n_users))
        isolation_ok = users == expected
        notes = f"{n_users} users x {ops_per_user} ops; isolation={'OK' if isolation_ok else 'FAIL'}"
        if errors:
            notes += f"; ERRORS={len(errors)} (first: {errors[0]})"
    finally:
        mgr.close_all()
        shutil.rmtree(tmp, ignore_errors=True)

    return Result(
        name=f"concurrent_users [{embedder_type}] ({n_users}u x {ops_per_user}ops)",
        iters=n_users,
        samples_ms=samples,
        notes=notes,
    )
