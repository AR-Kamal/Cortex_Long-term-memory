"""
Performance timing utilities.

The entertainment AI companion needs sub-second retrieval.
This module helps measure and enforce that constraint.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Generator


@contextmanager
def timer(label: str = "", warn_ms: float = 1000) -> Generator[dict, None, None]:
    """Context manager that times a block and optionally warns if slow.

    Usage:
        with timer("retrieval", warn_ms=500) as t:
            results = engine.recall(query)
        print(f"Took {t['elapsed_ms']:.1f}ms")
    """
    result: dict = {"elapsed_ms": 0.0, "label": label}
    start = time.perf_counter()
    try:
        yield result
    finally:
        elapsed = (time.perf_counter() - start) * 1000
        result["elapsed_ms"] = elapsed
        if warn_ms and elapsed > warn_ms:
            print(f"[SLOW] {label}: {elapsed:.1f}ms (threshold: {warn_ms}ms)")


class PerformanceTracker:
    """Track timing statistics across multiple operations."""

    def __init__(self) -> None:
        self._timings: dict[str, list[float]] = {}

    def record(self, operation: str, elapsed_ms: float) -> None:
        if operation not in self._timings:
            self._timings[operation] = []
        self._timings[operation].append(elapsed_ms)
        # Keep only last 1000 measurements
        if len(self._timings[operation]) > 1000:
            self._timings[operation] = self._timings[operation][-1000:]

    def stats(self, operation: str) -> dict[str, float]:
        """Get min/max/avg/p95 for an operation."""
        times = self._timings.get(operation, [])
        if not times:
            return {"count": 0, "avg_ms": 0, "min_ms": 0, "max_ms": 0, "p95_ms": 0}
        sorted_times = sorted(times)
        p95_idx = int(len(sorted_times) * 0.95)
        return {
            "count": len(times),
            "avg_ms": sum(times) / len(times),
            "min_ms": sorted_times[0],
            "max_ms": sorted_times[-1],
            "p95_ms": sorted_times[min(p95_idx, len(sorted_times) - 1)],
        }

    def report(self) -> str:
        """Human-readable performance report."""
        lines = ["=== Cortex Performance Report ==="]
        for op in sorted(self._timings):
            s = self.stats(op)
            lines.append(
                f"  {op}: avg={s['avg_ms']:.1f}ms "
                f"p95={s['p95_ms']:.1f}ms "
                f"({s['count']} calls)"
            )
        return "\n".join(lines)
