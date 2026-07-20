"""Retrieval *quality* evaluation — the metric a memory system lives or dies by.

The rest of `benchmarks/` measures latency (how fast is recall?). This module
measures *correctness of ranking* (does recall return the RIGHT memories?).

Two evaluation modes, both over the same hand-labeled companion-domain dataset:

  * ``embedder``  — rank the corpus purely by embedder cosine similarity to the
                    query. Isolates the semantic quality of the embedding model
                    with no keyword index, graph, or re-ranking involved.
  * ``engine``    — drive the full ``CortexEngine.recall()`` pipeline
                    (vector + keyword fusion + ripple + ranking). This is the
                    real end-to-end product metric.

Standard information-retrieval metrics are reported: Hit-rate@k, Recall@k,
Precision@k, MRR, nDCG@k, and MAP. All stdlib-only, no pytest dependency —
matching the conventions of the latency benchmarks in this package.

  python -m benchmarks.quality                     # builtin embedder
  python -m benchmarks.quality --embedder both     # builtin + transformer
  python -m benchmarks.quality --mode engine       # end-to-end pipeline
  python -m benchmarks.quality --json out.json     # also write a JSON report

Relevance judgments (``QRELS``) are the author's labels. Many queries share no
vocabulary with their relevant memories ("tell me about my pets" → "My dog Max
...") specifically so the dataset rewards *semantic* matching, not just lexical
overlap. Lexical-overlap queries are included as controls.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import tempfile
from dataclasses import dataclass, field

from cortex import CortexEngine, CortexConfig
from cortex.config import EmbeddingConfig


# --------------------------------------------------------------------------
# Labeled dataset — companion-domain "memories" and natural recall queries.
# --------------------------------------------------------------------------

# Each entry is one memory (a fact the companion knows about the user).
CORPUS: list[str] = [
    "My dog Max loves playing fetch at the park every Saturday morning.",   # 0
    "I adopted a kitten named Luna last month and she is a grey tabby.",     # 1
    "Sarah and I went hiking up Bear Mountain last weekend.",                # 2
    "I am learning to play the acoustic guitar and practice chords daily.",  # 3
    "My favorite book this year was Project Hail Mary by Andy Weir.",        # 4
    "I work as a data analyst at a fintech startup downtown.",               # 5
    "The quarterly performance review with my manager is next Tuesday.",     # 6
    "I have been feeling anxious about my upcoming dentist appointment.",    # 7
    "My mom is hosting Thanksgiving dinner this year at her place.",         # 8
    "I started a vegetarian diet two weeks ago and I feel great.",           # 9
    "My sister Emma just graduated from college with a nursing degree.",     # 10
    "We watched Dune Part Two on movie night with friends on Friday.",       # 11
    "I am training for a half marathon in the spring, running four days a week.",  # 12
    "My lower back has been sore since I started the new weightlifting program.",  # 13
    "I visited Iceland last year and the glaciers were breathtaking.",       # 14
    "I am trying to learn Spanish with a language app on my commute.",       # 15
    "My best friend Jake is getting married in June and I am the best man.", # 16
    "I love cooking and last night I made a spicy Thai green curry.",        # 17
    "Our team shipped the new mobile app release ahead of schedule.",        # 18
    "I adopted my dog Max from a shelter when he was a tiny puppy.",         # 19
    "Grandma's eightieth birthday party is at the end of this month.",       # 20
    "I have been stressed at work lately with very tight project deadlines.",# 21
    "I play video games online with my friends most weekend evenings.",      # 22
    "My partner and I are planning a road trip along the coast this summer.",# 23
]

# query -> set of relevant corpus indices (author relevance judgments).
QRELS: list[tuple[str, set[int]]] = [
    ("tell me about my pets",                 {0, 1, 19}),   # "pets" never appears (semantic)
    ("do I have a dog",                        {0, 19}),      # lexical control
    ("music and playing instruments",          {3}),          # guitar (semantic)
    ("what books have I read",                 {4}),          # book/books
    ("how is work going",                      {5, 6, 18, 21}),
    ("what makes me anxious or stressed",      {7, 21}),      # emotion semantics
    ("who is in my family",                    {8, 10, 20}),  # "family" never appears (semantic)
    ("what am I learning these days",          {3, 15}),
    ("am I exercising or staying active",      {12, 13}),     # "exercise" never appears (semantic)
    ("tell me about my friends",               {2, 16, 22}),  # Sarah, Jake, gaming friends
    ("any upcoming celebrations or events",    {8, 16, 20}),  # semantic
    ("what do I like to cook or eat",          {9, 17}),
    ("my travel experiences",                  {14, 23}),     # "travel" never appears (semantic)
    ("what did I do last weekend",             {2, 11}),
]


# --------------------------------------------------------------------------
# IR metrics (binary relevance).
# --------------------------------------------------------------------------

def _dcg(rels: list[int]) -> float:
    """Discounted cumulative gain of a ranked list of 0/1 relevance flags."""
    return sum(rel / math.log2(i + 2) for i, rel in enumerate(rels))


def _ndcg_at_k(ranked_ids: list[int], relevant: set[int], k: int) -> float:
    gains = [1 if mid in relevant else 0 for mid in ranked_ids[:k]]
    dcg = _dcg(gains)
    ideal = _dcg([1] * min(len(relevant), k))
    return dcg / ideal if ideal > 0 else 0.0


def _average_precision(ranked_ids: list[int], relevant: set[int]) -> float:
    """AP over the full returned ranking (0 if no relevant retrieved)."""
    if not relevant:
        return 0.0
    hits = 0
    score = 0.0
    for i, mid in enumerate(ranked_ids):
        if mid in relevant:
            hits += 1
            score += hits / (i + 1)
    return score / len(relevant)


def _reciprocal_rank(ranked_ids: list[int], relevant: set[int]) -> float:
    for i, mid in enumerate(ranked_ids):
        if mid in relevant:
            return 1.0 / (i + 1)
    return 0.0


@dataclass
class QualityResult:
    """Aggregated retrieval-quality metrics over the full query set."""
    name: str
    n_queries: int
    metrics: dict[str, float] = field(default_factory=dict)
    notes: str = ""

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "n_queries": self.n_queries,
            "metrics": {k: round(v, 4) for k, v in self.metrics.items()},
            "notes": self.notes,
        }


# Metric columns reported, in order.
_METRIC_KEYS = ["hit@1", "hit@3", "hit@5", "recall@5", "prec@5", "mrr", "ndcg@5", "map"]


def _score_rankings(
    name: str,
    rankings: list[tuple[set[int], list[int]]],
    notes: str = "",
) -> QualityResult:
    """Aggregate per-query (relevant, ranked_ids) into mean metrics."""
    acc = {key: 0.0 for key in _METRIC_KEYS}
    for relevant, ranked in rankings:
        for k in (1, 3, 5):
            top = ranked[:k]
            acc[f"hit@{k}"] += 1.0 if (relevant & set(top)) else 0.0
        top5 = ranked[:5]
        n_rel_in_top5 = len(relevant & set(top5))
        acc["recall@5"] += n_rel_in_top5 / len(relevant) if relevant else 0.0
        acc["prec@5"] += n_rel_in_top5 / 5.0
        acc["mrr"] += _reciprocal_rank(ranked, relevant)
        acc["ndcg@5"] += _ndcg_at_k(ranked, relevant, 5)
        acc["map"] += _average_precision(ranked, relevant)

    n = len(rankings)
    metrics = {key: (acc[key] / n if n else 0.0) for key in _METRIC_KEYS}
    return QualityResult(name=name, n_queries=n, metrics=metrics, notes=notes)


# --------------------------------------------------------------------------
# Evaluation modes.
# --------------------------------------------------------------------------

def _make_embedder(embedder_type: str):
    if embedder_type == "transformer":
        from cortex.embedding import TransformerEmbedder
        return TransformerEmbedder()
    from cortex.embedding import BuiltinEmbedder
    return BuiltinEmbedder()


def evaluate_embedder(embedder_type: str = "builtin") -> QualityResult:
    """Rank the corpus by pure embedder cosine similarity for each query.

    No keyword index, no graph — this isolates the embedder's semantic
    discrimination, which is the core signal feeding ripple retrieval.
    """
    embedder = _make_embedder(embedder_type)

    # Build IDF over the corpus first (the engine persists IDF; mirror that
    # so the builtin embedder's TF-IDF weighting is realistic).
    if hasattr(embedder, "update_idf"):
        for text in CORPUS:
            embedder.update_idf(text)

    corpus_vecs = [embedder.embed(text) for text in CORPUS]

    rankings: list[tuple[set[int], list[int]]] = []
    for query, relevant in QRELS:
        qv = embedder.embed(query)
        sims = [(i, embedder.similarity(qv, cv)) for i, cv in enumerate(corpus_vecs)]
        sims.sort(key=lambda x: x[1], reverse=True)
        ranked_ids = [i for i, _ in sims]
        rankings.append((relevant, ranked_ids))

    return _score_rankings(
        f"embedder [{embedder_type}]", rankings,
        notes="pure cosine ranking; isolates embedding semantics",
    )


def evaluate_engine(embedder_type: str = "builtin") -> QualityResult:
    """Drive the full CortexEngine.recall() pipeline end-to-end.

    Each corpus item is stored as a distinct semantic fact (distinct
    categories prevent belief-revision supersession from interfering).
    Recall returns ranked memories; we map them back to corpus indices.
    """
    tmp = tempfile.mkdtemp(prefix="cortex_quality_")
    try:
        cfg = CortexConfig(
            embedding=EmbeddingConfig(embedder_type=embedder_type),
            data_dir=tmp,
            user_id="quality_user",
        )
        engine = CortexEngine(cfg)
        engine.start_session()

        id_to_idx: dict[str, int] = {}
        for i, text in enumerate(CORPUS):
            mem = engine.store_fact(text, category=f"item_{i}")
            id_to_idx[mem.id] = i

        rankings: list[tuple[set[int], list[int]]] = []
        for query, relevant in QRELS:
            results = engine.recall(query, max_results=10)
            ranked_ids = [
                id_to_idx[r.memory.id]
                for r in results
                if r.memory.id in id_to_idx
            ]
            rankings.append((relevant, ranked_ids))

        engine.close()
        return _score_rankings(
            f"engine [{embedder_type}]", rankings,
            notes="full recall() pipeline: vector+keyword fusion, ripple, ranking",
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# --------------------------------------------------------------------------
# Reporting.
# --------------------------------------------------------------------------

def format_quality_table(results: list[QualityResult]) -> str:
    hdr = ("scenario", "queries", *_METRIC_KEYS)
    rows: list[tuple] = []
    for r in results:
        row = (r.name, str(r.n_queries),
               *[f"{r.metrics.get(k, 0.0):.3f}" for k in _METRIC_KEYS])
        rows.append(row)

    widths = [len(h) for h in hdr]
    for row in rows:
        widths = [max(w, len(c)) for w, c in zip(widths, row)]
    widths[0] = max(widths[0], 22)

    def fmt(row):
        return "  ".join(c.ljust(w) for c, w in zip(row, widths))

    out = [fmt(hdr), "  ".join("-" * w for w in widths)]
    out.extend(fmt(r) for r in rows)
    return "\n".join(out)


def _resolve_embedders(choice: str) -> list[str]:
    def transformer_ok() -> bool:
        try:
            from cortex.embedding import TransformerEmbedder  # noqa: F401
            TransformerEmbedder()  # actually constructs (model present?)
            return True
        except Exception:
            return False

    if choice == "builtin":
        return ["builtin"]
    if choice == "transformer":
        if not transformer_ok():
            print("ERROR: transformer embedder unavailable", file=sys.stderr)
            sys.exit(2)
        return ["transformer"]
    if choice == "both":
        return ["builtin"] + (["transformer"] if transformer_ok() else [])
    raise ValueError(choice)


def main() -> int:
    ap = argparse.ArgumentParser(prog="benchmarks.quality")
    ap.add_argument("--embedder", choices=["builtin", "transformer", "both"],
                    default="builtin")
    ap.add_argument("--mode", choices=["embedder", "engine", "both"],
                    default="both")
    ap.add_argument("--json", dest="json_out", default=None,
                    help="write JSON report to path")
    args = ap.parse_args()

    embedders = _resolve_embedders(args.embedder)
    results: list[QualityResult] = []

    for emb in embedders:
        if args.mode in ("embedder", "both"):
            print(f"[{emb}] evaluating embedder ranking...", flush=True)
            results.append(evaluate_embedder(emb))
        if args.mode in ("engine", "both"):
            print(f"[{emb}] evaluating full engine recall...", flush=True)
            results.append(evaluate_engine(emb))

    print("\n" + format_quality_table(results))
    print(f"\n{len(QRELS)} queries, {len(CORPUS)} memories. "
          "Metrics are means across queries; higher is better.")

    if args.json_out:
        payload = {
            "dataset": {"n_corpus": len(CORPUS), "n_queries": len(QRELS)},
            "embedders": embedders,
            "mode": args.mode,
            "results": [r.to_dict() for r in results],
        }
        with open(args.json_out, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"\nJSON written to {args.json_out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
