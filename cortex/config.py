"""
Cortex Memory System - Configuration

Tunable parameters for every subsystem. Defaults are optimized for
an entertainment AI companion: fast retrieval, rich emotional memory,
moderate consolidation frequency.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class StorageConfig:
    """Where and how memories are persisted."""
    db_path: str = "cortex_memory.db"
    wal_mode: bool = True  # Write-ahead logging for concurrent reads
    max_memories: int = 1_000_000
    auto_vacuum: bool = True
    max_cache_embeddings: int = 5000  # Max embeddings held in RAM; rest streamed from DB


@dataclass
class EmbeddingConfig:
    """Controls the embedding system.

    Set embedder_type to "transformer" to use sentence-transformers
    instead of the default spectral hash projection. Requires:
        pip install sentence-transformers
    """
    embedder_type: str = "builtin"   # "builtin" (zero-dep) or "transformer"
    # Built-in embedder settings
    dimensions: int = 256            # Vector dimensions (higher = more precise, slower)
    ngram_range: tuple[int, int] = (2, 4)  # Character n-gram range
    use_word_bigrams: bool = True
    hash_seed: int = 42             # Deterministic random projection
    num_hash_features: int = 8192   # Sparse vector size before projection
    # Transformer embedder settings (only used when embedder_type="transformer")
    transformer_model: str = "all-MiniLM-L6-v2"
    transformer_device: str = "cpu"  # "cpu", "cuda", or "mps"
    # Migration: auto re-embed all memories when embedder type/dimensions change
    auto_migrate: bool = False


@dataclass
class NERConfig:
    """Named Entity Recognition settings (optional spaCy integration).

    When enabled, spaCy NER supplements the regex-based extraction in
    the relationship tracker and consolidator. Requires:
        pip install spacy
        python -m spacy download en_core_web_sm
    """
    enabled: bool = False
    spacy_model: str = "en_core_web_sm"


@dataclass
class EmotionConfig:
    """Automatic emotion detection from message text.

    When auto_detect is True, store_message() auto-detects emotional
    state from text when the caller doesn't provide one explicitly.

    detector_type:
        "builtin" — keyword-based, zero dependencies, fast (~0.1ms)
        "transformer" — HuggingFace pipeline, requires: pip install transformers torch
    """
    auto_detect: bool = False
    detector_type: str = "builtin"  # "builtin" or "transformer"
    transformer_model: str = "j-hartmann/emotion-english-distilroberta-base"
    transformer_device: str = "cpu"


@dataclass
class DecayConfig:
    """Memory decay parameters (ACT-R inspired)."""
    default_decay_rate: float = 0.05
    emotional_persistence_factor: float = 0.15
    reinforcement_bonus: float = 0.1
    minimum_strength: float = 0.01   # Below this, memory is eligible for pruning
    prune_interval_hours: float = 24  # How often to prune dead memories


@dataclass
class RetrievalConfig:
    """Controls the ripple retrieval algorithm."""
    max_results: int = 10
    max_ripple_depth: int = 3         # How many hops in the association graph
    ripple_decay_factor: float = 0.6  # Activation drops per hop
    min_relevance_threshold: float = 0.1
    # Score weights
    w_relevance: float = 0.35
    w_strength: float = 0.20
    w_emotional: float = 0.20
    w_association: float = 0.25
    # How many candidates to fetch from each layer before ranking
    candidates_per_layer: int = 50


@dataclass
class ConsolidationConfig:
    """Controls how episodic memories consolidate into semantic memories."""
    min_episodes_to_consolidate: int = 5   # Minimum episodes about same topic
    consolidation_interval_hours: float = 1  # How often consolidation runs
    similarity_threshold: float = 0.6       # How similar episodes must be to cluster
    max_cluster_size: int = 20
    auto_consolidate: bool = True
    use_llm: bool = False
    llm_max_cluster_tokens: int = 2000


@dataclass
class GraphConfig:
    """Association graph parameters."""
    max_associations_per_memory: int = 20
    auto_associate_threshold: float = 0.5  # Auto-create links above this similarity
    temporal_window_seconds: float = 300   # Memories within 5 min get temporal links
    min_association_strength: float = 0.05  # Below this, prune the edge


@dataclass
class SensoryConfig:
    """Working memory / sensory buffer."""
    max_buffer_size: int = 50  # Max conversation turns to keep in active buffer
    summary_threshold: int = 20  # Summarize after this many turns


@dataclass
class ScaleConfig:
    """Scaling parameters for multi-user, long-term deployments.

    An entertainment AI companion will talk to many users, daily,
    for months or years. These settings control how the system
    manages growth so it doesn't grind to a halt.
    """
    # Per-user sharding: each user gets their own SQLite file.
    # This is the single biggest scaling win — isolates users completely.
    per_user_sharding: bool = True

    # Max database connections to keep open simultaneously.
    # LRU eviction closes idle users' connections.
    max_open_shards: int = 50

    # Close idle database connections after this many seconds.
    idle_close_seconds: float = 300.0

    # Hard cap on active (non-archived) memories per user.
    # When exceeded, weakest memories are archived automatically.
    max_memories_per_user: int = 10_000

    # Archival: old weak consolidated episodes move to archived state.
    # They're excluded from searches but kept on disk for recovery.
    archive_after_days: float = 60          # Age threshold
    archive_strength_threshold: float = 0.15  # Strength threshold

    # Only archive memories that have already been consolidated
    # (their knowledge extracted into semantic facts).
    archive_consolidated_only: bool = True

    # How often to run archival maintenance (during consolidation).
    archive_batch_size: int = 500


@dataclass
class CortexConfig:
    """Master configuration for the entire Cortex memory system."""
    storage: StorageConfig = field(default_factory=StorageConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    ner: NERConfig = field(default_factory=NERConfig)
    emotion: EmotionConfig = field(default_factory=EmotionConfig)
    decay: DecayConfig = field(default_factory=DecayConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    consolidation: ConsolidationConfig = field(default_factory=ConsolidationConfig)
    graph: GraphConfig = field(default_factory=GraphConfig)
    sensory: SensoryConfig = field(default_factory=SensoryConfig)
    scale: ScaleConfig = field(default_factory=ScaleConfig)

    # Global
    user_id: str = "default"
    data_dir: str = "./cortex_data"

    def resolve_db_path(self) -> Path:
        """Get the full database path."""
        base = Path(self.data_dir)
        base.mkdir(parents=True, exist_ok=True)
        return base / self.storage.db_path
