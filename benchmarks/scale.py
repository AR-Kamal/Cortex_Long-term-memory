"""Scale benchmarks — does Cortex hold its latency SLA at the corpus sizes it
is actually designed for?

The latency suite in scenarios.py tops out at corpus=200. But the system targets
``max_memories_per_user = 10_000`` "over months or years", and crosses two
internal thresholds along the way that small corpora never exercise:

  * > 50 memories      → the IVF index uses multiple cells (not a single
                         scan-everything cell).
  * > max_cache_embeddings (default 5000) → the embedding cache goes partial and
                         ``search_by_vector`` takes the Round 17 complete
                         linear-scan fallback instead of the IVF fast path.

This module measures recall latency at 1k / 5k / 10k memories, and crucially
compares the partial-cache (linear-scan fallback) and complete-cache (IVF) paths
at the SAME corpus size so the cost of the fallback is isolated.

  python -m benchmarks.scale                       # builtin, default sizes
  python -m benchmarks.scale --sizes 1000,5000     # custom sizes
  python -m benchmarks.scale --embedder transformer
  python -m benchmarks.scale --json scale.json

Seeding goes through the storage layer directly (one INSERT + cache update per
memory) rather than engine.store_fact(), whose per-insert supersession check is
O(corpus) and would make seeding 10k memories O(n^2). Recall — the thing under
test — still runs the full engine pipeline.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import tempfile

from cortex import CortexEngine, CortexConfig
from cortex.config import EmbeddingConfig, StorageConfig
from cortex.types import Memory, MemoryType
from cortex.utils.text import extract_keywords

from .harness import Result, run_bench, format_table


_SUBJECTS = [
    "my dog Max", "my sister Emma", "the hiking trip", "work deadlines",
    "the guitar lessons", "Sarah's wedding", "the Italy vacation",
    "my morning runs", "the new apartment", "mom's birthday", "the book club",
    "my coffee habit", "the gaming nights", "the cooking class", "the dentist",
]
_PREDICATES = [
    "was really memorable this week", "keeps coming up in conversation",
    "made me feel surprisingly happy", "has been stressful lately",
    "is something I want to remember", "happened again yesterday",
    "reminded me of an old friend", "turned out better than expected",
]
_QUERIES = [
    "tell me about my pets", "how is work going", "what did I do recently",
    "who is in my family", "what are my hobbies", "how have I been feeling",
    "any upcoming events", "what makes me happy",
]


def _seed(engine: CortexEngine, n: int) -> None:
    """Bulk-seed n distinct memories through the storage layer."""
    rng = random.Random(1234)
    user = engine.config.user_id
    embedder = engine._embedder
    for i in range(n):
        subj = _SUBJECTS[i % len(_SUBJECTS)]
        pred = rng.choice(_PREDICATES)
        text = f"{subj} {pred} (note {i})"
        emb = embedder.embed(text)
        embedder.update_idf(text)
        mem = Memory(
            content=text, summary=text, memory_type=MemoryType.SEMANTIC,
            user_id=user, embedding=emb,
        )
        engine._storage.store_memory(mem, keywords=extract_keywords(text, top_k=10))


def _make_engine(embedder_type: str, max_cache: int) -> tuple[CortexEngine, str]:
    tmp = tempfile.mkdtemp(prefix="cortex_scale_")
    cfg = CortexConfig(
        embedding=EmbeddingConfig(embedder_type=embedder_type),
        storage=StorageConfig(max_cache_embeddings=max_cache),
        data_dir=tmp,
        user_id="scale_user",
    )
    return CortexEngine(cfg), tmp


def bench_recall_at_scale(
    n: int, embedder_type: str, max_cache: int, iters: int = 20,
) -> Result:
    engine, tmp = _make_engine(embedder_type, max_cache)
    try:
        _seed(engine, n)
        engine.start_session()
        # Touch the embedding cache / index once so the first timed call
        # isn't paying one-off build cost.
        engine.recall(_QUERIES[0])
        q = [0]

        def recall_one():
            q[0] += 1
            engine.recall(_QUERIES[q[0] % len(_QUERIES)])

        partial = n > max_cache
        label = "partial/linear" if partial else "complete/IVF"
        return run_bench(
            f"recall n={n} [{embedder_type}] ({label})",
            recall_one, iters=iters, warmup=3, sla_ms=2000.0,
            notes=f"corpus={n}, max_cache={max_cache}",
        )
    finally:
        try:
            engine.close()
        except Exception:
            pass
        shutil.rmtree(tmp, ignore_errors=True)


def run_all(embedder_type: str, sizes: list[int]) -> list[Result]:
    results: list[Result] = []
    for n in sizes:
        # Complete-cache path: cache big enough to hold the whole corpus (IVF).
        print(f"[{embedder_type}] recall n={n} (complete/IVF)...", flush=True)
        results.append(bench_recall_at_scale(n, embedder_type, max_cache=n + 1000))
        # Partial-cache path: default 5000 cap → linear-scan fallback when n>5000.
        if n > 5000:
            print(f"[{embedder_type}] recall n={n} (partial/linear fallback)...", flush=True)
            results.append(bench_recall_at_scale(n, embedder_type, max_cache=5000))
    return results


def main() -> int:
    ap = argparse.ArgumentParser(prog="benchmarks.scale")
    ap.add_argument("--embedder", choices=["builtin", "transformer"], default="builtin")
    ap.add_argument("--sizes", default="1000,5000,10000",
                    help="comma-separated corpus sizes")
    ap.add_argument("--json", dest="json_out", default=None)
    args = ap.parse_args()

    sizes = [int(s) for s in args.sizes.split(",") if s.strip()]
    results = run_all(args.embedder, sizes)

    print("\n" + format_table(results))
    failed = [r for r in results if r.passes_sla is False]
    if failed:
        print(f"\nSLA FAILURES: {len(failed)}")
        for r in failed:
            print(f"  - {r.name}: p95={r.p95:.1f}ms > {r.sla_ms:.0f}ms")

    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump([r.to_dict() for r in results], f, indent=2)
        print(f"\nJSON written to {args.json_out}")

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
