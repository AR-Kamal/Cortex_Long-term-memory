"""Single-engine benchmark scenarios.

Each scenario builds a fresh engine in a tempdir, runs the workload,
and returns a Result. Engines are torn down between scenarios so
runs are independent.
"""

from __future__ import annotations

import random
import shutil
import tempfile
import time
from pathlib import Path

from cortex import CortexEngine, CortexConfig
from cortex.config import EmbeddingConfig
from cortex.types import Memory, MemoryType

from .harness import Result, run_bench


# Realistic-ish conversation snippets seeded for reproducibility.
_RNG = random.Random(42)
_MESSAGES = [
    "My dog Max loves playing fetch in the park on Saturdays.",
    "I went hiking with Sarah last weekend and we saw three deer.",
    "Work has been stressful lately, the quarterly review is next Tuesday.",
    "My mom called to remind me about Thanksgiving dinner.",
    "I'm trying to learn Spanish — duolingo is fun but slow.",
    "Just finished reading Project Hail Mary, absolutely loved it.",
    "The new coffee shop on Elm Street has incredible pastries.",
    "Feeling anxious about the dentist appointment tomorrow morning.",
    "Played guitar for two hours, finally got the bridge of that song right.",
    "Dad sent photos from his trip to Iceland, the glaciers look unreal.",
    "I think I need to update my resume, considering switching jobs.",
    "Tried a new vegan recipe — cauliflower wings, surprisingly good.",
    "Movie night with friends Friday, we picked Dune Part Two.",
    "My back has been hurting since I started the new gym routine.",
    "The neighbor's cat keeps sneaking into our yard, it's adorable.",
]
_QUERIES = [
    "tell me about my pets",
    "what did I do last weekend",
    "how is work going",
    "what books have I read",
    "who have I been spending time with",
    "what am I learning",
    "how have I been feeling",
]


def _make_config(tmpdir: str, embedder_type: str = "builtin") -> CortexConfig:
    cfg = CortexConfig(
        embedding=EmbeddingConfig(embedder_type=embedder_type),
        data_dir=tmpdir,
        user_id="bench_user",
    )
    return cfg


def _make_engine(embedder_type: str = "builtin") -> tuple[CortexEngine, str]:
    tmp = tempfile.mkdtemp(prefix="cortex_bench_")
    engine = CortexEngine(_make_config(tmp, embedder_type))
    engine.start_session()
    return engine, tmp


def _cleanup(engine: CortexEngine, tmp: str) -> None:
    try:
        engine.close()
    except Exception:
        pass
    shutil.rmtree(tmp, ignore_errors=True)


def _seed(engine: CortexEngine, n: int) -> None:
    """Seed the engine with n messages so recall has something to hit."""
    for i in range(n):
        msg = _MESSAGES[i % len(_MESSAGES)]
        engine.store_message("user", msg + f" (variant {i})")


def bench_store_message(embedder_type: str = "builtin", iters: int = 50) -> Result:
    engine, tmp = _make_engine(embedder_type)
    try:
        # Warm the pipeline with a few messages so we measure steady state.
        _seed(engine, 20)
        counter = [0]

        def store_one():
            counter[0] += 1
            msg = _MESSAGES[counter[0] % len(_MESSAGES)]
            engine.store_message("user", msg)

        return run_bench(
            f"store_message [{embedder_type}]",
            store_one,
            iters=iters,
            warmup=5,
            sla_ms=1000.0,
            notes="single message into seeded engine",
        )
    finally:
        _cleanup(engine, tmp)


def bench_recall(embedder_type: str = "builtin", seed_n: int = 200, iters: int = 30) -> Result:
    engine, tmp = _make_engine(embedder_type)
    try:
        _seed(engine, seed_n)
        # Force a session end so memories are persisted, then resume.
        engine.end_session()
        engine.start_session()
        q_counter = [0]

        def recall_one():
            q_counter[0] += 1
            engine.recall(_QUERIES[q_counter[0] % len(_QUERIES)])

        return run_bench(
            f"recall [{embedder_type}] (corpus={seed_n})",
            recall_one,
            iters=iters,
            warmup=3,
            sla_ms=2000.0,
            notes=f"corpus of {seed_n} memories",
        )
    finally:
        _cleanup(engine, tmp)


def bench_end_session(embedder_type: str = "builtin", turns: int = 30, iters: int = 10) -> Result:
    """Measure end_session — this is where pre_embed_batch pays off."""
    state: dict = {}

    def setup():
        engine, tmp = _make_engine(embedder_type)
        engine.start_session()
        for i in range(turns):
            engine.store_message("user", _MESSAGES[i % len(_MESSAGES)])
        state["engine"] = engine
        state["tmp"] = tmp

    def run():
        state["engine"].end_session()

    def teardown():
        _cleanup(state["engine"], state["tmp"])

    return run_bench(
        f"end_session [{embedder_type}] ({turns} turns)",
        run,
        iters=iters,
        warmup=2,
        setup=setup,
        teardown=teardown,
        notes=f"flushes {turns} buffered turns; exercises pre_embed_batch",
    )


def bench_consolidate(embedder_type: str = "builtin", seed_n: int = 150, iters: int = 5) -> Result:
    state: dict = {}

    def setup():
        engine, tmp = _make_engine(embedder_type)
        _seed(engine, seed_n)
        engine.end_session()
        state["engine"] = engine
        state["tmp"] = tmp

    def run():
        state["engine"].consolidate()

    def teardown():
        _cleanup(state["engine"], state["tmp"])

    return run_bench(
        f"consolidate [{embedder_type}] (corpus={seed_n})",
        run,
        iters=iters,
        warmup=1,
        setup=setup,
        teardown=teardown,
        notes="episodic -> semantic clustering + extraction",
    )


def bench_batch_embed_speedup(embedder_type: str, n: int = 64) -> tuple[Result, Result]:
    """Compare sequential vs batched embedding for the same text set.

    Returns (sequential_result, batched_result). Speedup ratio = seq.mean / batch.mean.
    """
    from cortex.embedding import BuiltinEmbedder

    if embedder_type == "transformer":
        try:
            from cortex.embedding import TransformerEmbedder
            embedder = TransformerEmbedder()
        except ImportError:
            raise RuntimeError("transformer embedder unavailable")
    else:
        embedder = BuiltinEmbedder()

    texts = [_MESSAGES[i % len(_MESSAGES)] + f" #{i}" for i in range(n)]

    def seq():
        for t in texts:
            embedder.embed(t)

    def batched():
        if hasattr(embedder, "embed_batch"):
            embedder.embed_batch(texts)
        else:
            for t in texts:
                embedder.embed(t)

    seq_r = run_bench(
        f"embed seq [{embedder_type}] (n={n})", seq, iters=10, warmup=2,
        notes=f"{n} texts, one-by-one",
    )
    bat_r = run_bench(
        f"embed batch [{embedder_type}] (n={n})", batched, iters=10, warmup=2,
        notes=f"{n} texts via embed_batch",
    )
    return seq_r, bat_r
