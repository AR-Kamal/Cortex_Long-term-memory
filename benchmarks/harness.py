"""Benchmark harness — stdlib-only timing primitives.

A Bench runs a callable many times, optionally with per-iteration
setup/teardown, and reports p50/p95/p99/mean in milliseconds.
"""

from __future__ import annotations

import gc
import statistics
import time
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class Result:
    name: str
    iters: int
    samples_ms: list[float] = field(default_factory=list)
    sla_ms: float | None = None  # documented constraint, if any
    notes: str = ""

    @property
    def p50(self) -> float:
        return statistics.median(self.samples_ms)

    @property
    def p95(self) -> float:
        return _percentile(self.samples_ms, 95)

    @property
    def p99(self) -> float:
        return _percentile(self.samples_ms, 99)

    @property
    def mean(self) -> float:
        return statistics.fmean(self.samples_ms)

    @property
    def min(self) -> float:
        return min(self.samples_ms)

    @property
    def max(self) -> float:
        return max(self.samples_ms)

    @property
    def passes_sla(self) -> bool | None:
        if self.sla_ms is None:
            return None
        return self.p95 <= self.sla_ms

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "iters": self.iters,
            "p50_ms": round(self.p50, 3),
            "p95_ms": round(self.p95, 3),
            "p99_ms": round(self.p99, 3),
            "mean_ms": round(self.mean, 3),
            "min_ms": round(self.min, 3),
            "max_ms": round(self.max, 3),
            "sla_ms": self.sla_ms,
            "passes_sla": self.passes_sla,
            "notes": self.notes,
        }


def _percentile(samples: list[float], pct: float) -> float:
    if not samples:
        return 0.0
    s = sorted(samples)
    k = (len(s) - 1) * (pct / 100.0)
    f, c = int(k), min(int(k) + 1, len(s) - 1)
    if f == c:
        return s[f]
    return s[f] + (s[c] - s[f]) * (k - f)


def run_bench(
    name: str,
    fn: Callable[[], None],
    *,
    iters: int = 30,
    warmup: int = 3,
    setup: Callable[[], None] | None = None,
    teardown: Callable[[], None] | None = None,
    sla_ms: float | None = None,
    notes: str = "",
) -> Result:
    """Time `fn` over `iters` iterations after `warmup` discarded runs.

    setup/teardown run once per iteration (not timed).
    """
    samples: list[float] = []
    for i in range(warmup + iters):
        if setup:
            setup()
        gc.collect()
        t0 = time.perf_counter()
        fn()
        elapsed = (time.perf_counter() - t0) * 1000.0
        if teardown:
            teardown()
        if i >= warmup:
            samples.append(elapsed)
    return Result(name=name, iters=iters, samples_ms=samples, sla_ms=sla_ms, notes=notes)


def format_table(results: list[Result]) -> str:
    """Pretty console table."""
    hdr = ("scenario", "iters", "p50", "p95", "p99", "mean", "SLA", "pass")
    widths = [max(len(h), 8) for h in hdr]
    rows: list[tuple] = []
    for r in results:
        sla = f"{r.sla_ms:.0f}" if r.sla_ms else "-"
        passes = "-" if r.passes_sla is None else ("OK" if r.passes_sla else "FAIL")
        row = (
            r.name,
            str(r.iters),
            f"{r.p50:.2f}",
            f"{r.p95:.2f}",
            f"{r.p99:.2f}",
            f"{r.mean:.2f}",
            sla,
            passes,
        )
        widths = [max(w, len(c)) for w, c in zip(widths, row)]
        rows.append(row)
    widths[0] = max(widths[0], 28)

    def fmt(row):
        return "  ".join(c.ljust(w) for c, w in zip(row, widths))

    out = [fmt(hdr), "  ".join("-" * w for w in widths)]
    out.extend(fmt(r) for r in rows)
    return "\n".join(out)
