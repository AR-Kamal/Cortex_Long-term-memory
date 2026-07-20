"""Benchmark suite entry point.

  python -m benchmarks                      # builtin embedder, full suite
  python -m benchmarks --embedder both      # builtin + transformer
  python -m benchmarks --quick              # smaller corpora, fewer iters
  python -m benchmarks --json out.json      # also write JSON report
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from .harness import Result, format_table
from .scenarios import (
    bench_store_message,
    bench_recall,
    bench_end_session,
    bench_consolidate,
    bench_batch_embed_speedup,
)
from .concurrent import bench_concurrent_users


def _transformer_available() -> bool:
    try:
        from cortex.embedding import TransformerEmbedder  # noqa: F401
        return True
    except ImportError:
        return False


def _resolve_embedders(choice: str) -> list[str]:
    if choice == "builtin":
        return ["builtin"]
    if choice == "transformer":
        if not _transformer_available():
            print("ERROR: sentence-transformers not installed", file=sys.stderr)
            sys.exit(2)
        return ["transformer"]
    if choice == "both":
        return ["builtin"] + (["transformer"] if _transformer_available() else [])
    raise ValueError(choice)


def run_all(embedders: list[str], quick: bool) -> list[Result]:
    results: list[Result] = []
    seed_n = 50 if quick else 200
    store_iters = 20 if quick else 50
    recall_iters = 10 if quick else 30
    end_iters = 5 if quick else 10
    cons_iters = 3 if quick else 5
    batch_n = 32 if quick else 64
    conc_users = 4 if quick else 8
    conc_ops = 10 if quick else 20

    for emb in embedders:
        print(f"\n=== embedder: {emb} ===", flush=True)
        print(f"[{emb}] store_message...", flush=True)
        results.append(bench_store_message(emb, iters=store_iters))
        print(f"[{emb}] recall...", flush=True)
        results.append(bench_recall(emb, seed_n=seed_n, iters=recall_iters))
        print(f"[{emb}] end_session...", flush=True)
        results.append(bench_end_session(emb, turns=30, iters=end_iters))
        print(f"[{emb}] consolidate...", flush=True)
        results.append(bench_consolidate(emb, seed_n=seed_n, iters=cons_iters))
        print(f"[{emb}] batch-embed speedup...", flush=True)
        try:
            seq, bat = bench_batch_embed_speedup(emb, n=batch_n)
            speedup = seq.mean / bat.mean if bat.mean else 0.0
            bat.notes += f"; speedup vs seq = {speedup:.2f}x"
            results.extend([seq, bat])
        except RuntimeError as e:
            print(f"  skipped: {e}", flush=True)
        print(f"[{emb}] concurrent users...", flush=True)
        results.append(bench_concurrent_users(
            n_users=conc_users, ops_per_user=conc_ops, embedder_type=emb,
        ))
    return results


def main() -> int:
    ap = argparse.ArgumentParser(prog="benchmarks")
    ap.add_argument("--embedder", choices=["builtin", "transformer", "both"], default="builtin")
    ap.add_argument("--quick", action="store_true", help="smaller workload for fast feedback")
    ap.add_argument("--json", dest="json_out", default=None, help="write JSON report to path")
    args = ap.parse_args()

    embedders = _resolve_embedders(args.embedder)
    t0 = time.perf_counter()
    results = run_all(embedders, quick=args.quick)
    elapsed = time.perf_counter() - t0

    print("\n" + format_table(results))
    print("\nNotes:")
    for r in results:
        if r.notes:
            print(f"  - {r.name}: {r.notes}")
    print(f"\nTotal wall time: {elapsed:.1f}s")

    failed = [r for r in results if r.passes_sla is False]
    if failed:
        print(f"\nSLA FAILURES: {len(failed)}")
        for r in failed:
            print(f"  - {r.name}: p95={r.p95:.1f}ms > SLA={r.sla_ms:.0f}ms")

    if args.json_out:
        payload = {
            "elapsed_s": round(elapsed, 2),
            "embedders": embedders,
            "quick": args.quick,
            "results": [r.to_dict() for r in results],
        }
        with open(args.json_out, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"\nJSON written to {args.json_out}")

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
