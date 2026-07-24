# Cortex — Brain-Inspired Long-Term Memory for AI Companions

Cortex is a multi-layered memory system designed from scratch for entertainment AI companions that need fast, rich, emotionally-aware long-term memory. It is **not** a RAG wrapper or vector database integration — it's a novel architecture inspired by how the human brain actually stores, connects, consolidates, and retrieves memories.

## What Makes Cortex Different

| Feature | Typical RAG | Cortex |
|---------|------------|--------|
| Storage | Flat vector store | Multi-layer (episodic, semantic, emotional) |
| Retrieval | Top-k cosine similarity | Ripple activation through association graph |
| Connections | None (isolated chunks) | Typed association graph (temporal, causal, thematic, emotional) |
| Decay | Static (everything stays forever) | ACT-R inspired decay with reinforcement |
| Emotions | Not considered | First-class emotional tagging + mood-congruent recall |
| Consolidation | Not supported | Episodic → semantic distillation (like sleep) |
| Privacy | Manual deletion | Selective forgetting (suppress/delete by topic, person, or time) |
| Social awareness | None | Relationship tracking + proactive memory surfacing |
| Dependencies | Requires embedding API + vector DB | Zero external dependencies (pure Python + SQLite) |
| Retrieval speed | Varies (network calls) | ~6ms average (local, no API calls) |

## Architecture

```
                    ┌─────────────────────────────────────┐
                    │  CortexEngine  │  AsyncCortexEngine  │
                    │         (The Orchestrator)           │
                    └──┬──────┬──────┬──────┬──────┬──────┘
                       │      │      │      │      │
     ┌─────────────────┼──────┼──────┼──────┼──────┼──────────────────┐
     │                 │      │      │      │      │                  │
┌────▼────┐ ┌─────────▼┐ ┌───▼───┐ ┌▼─────────┐ ┌▼──────────┐ ┌────▼────────┐
│ Sensory │ │ Episodic  │ │Semantic│ │Emotional │ │Identity   │ │Relationship │
│ Buffer  │ │  Layer    │ │ Layer  │ │  Layer   │ │  Layer    │ │  Tracker    │
│(Working │ │ (What     │ │(What I │ │ (How I   │ │(Who am I) │ │(Social web) │
│ Memory) │ │ happened) │ │ know)  │ │  felt)   │ │          │ │             │
└────┬────┘ └─────┬─────┘ └───┬───┘ └────┬─────┘ └─────┬────┘ └──────┬──────┘
     │            │            │          │             │             │
     │    ┌───────▼────────────▼──────────▼─────────────▼─────────────▼──┐
     │    │                                                              │
     │    │ ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌─────────┐ ┌──────┐ │
     │    │ │Proactive │ │Selective │ │   Mood   │ │ Habits  │ │Rapport│ │
     │    │ │ Memory   │ │Forgetting│ │  Tracker │ │ (routines│ │(trust │ │
     │    │ │("Reminds │ │ ("Forget │ │  (trends)│ │ & cycles)│ │ score)│ │
     │    │ │  me...") │ │   X")    │ │          │ │          │ │       │ │
     │    │ └──────────┘ └──────────┘ └──────────┘ └─────────┘ └──────┘ │
     │    │                     ┌────────────────────┐                  │
     │    │                     │ Calendar Awareness │                  │
     │    │                     │ (dates/birthdays)  │                  │
     │    │                     └────────────────────┘                  │
     └────┴──────────────┬──────────────────────────────────────────────┘
                         │
         ┌───────────────▼───────────────┐
         │  Association Graph + Ripple   │
         │     Retrieval Engine          │
         └───────────────┬───────────────┘
                         │
         ┌───────────────▼───────────────┐
         │   Consolidation Pipeline      │
         │  (Episodic → Semantic)        │
         └───────────────┬───────────────┘
                         │
         ┌───────────────▼───────────────┐
         │   SQLite Storage Backend      │  ← pluggable via
         │ (WAL mode, keyword index,     │    Embedder / StorageBackend
         │  per-user sharding, archival) │    Protocols (see protocols.py)
         └───────────────────────────────┘
```

## Key Innovations

### 1. Ripple Retrieval
Instead of returning the top-k most similar vectors, Cortex drops the query into the memory graph like a stone in water. Direct matches are the impact point, and activation spreads outward through associations. This finds contextually related memories that keyword/vector search alone would miss.

### 2. Multi-Layer Memory (Brain-Inspired)
- **Sensory Buffer**: Current conversation (like working memory / prefrontal cortex)
- **Episodic Layer**: Specific events and conversations (hippocampus)
- **Semantic Layer**: Distilled facts and knowledge with belief revision (neocortex)
- **Emotional Layer**: Emotional associations, mood-congruent recall (amygdala)
- **Identity Layer**: AI personality traits that never decay (stable self-model)
- **Relationship Tracker**: Social graph extracted from natural language (social cognition)
- **Habits Layer**: Recurring routines and cycles (basal ganglia — "you usually game on Fridays")
- **Rapport Tracker**: Relationship depth scoring (new → acquaintance → familiar → close)
- **Calendar Awareness**: Date-anchored memories (birthdays, anniversaries, deadlines)

### 3. Memory Consolidation
Like the brain during sleep, Cortex periodically "replays" episodic memories, clusters similar ones, and extracts semantic facts. This keeps the memory system lean while preserving important knowledge.

### 4. ACT-R Decay Model
Memories fade over time (logarithmic decay) but are strengthened by access (retrieval reinforcement) and emotional intensity (flashbulb memory effect). This naturally surfaces important, recent, and emotionally significant memories.

### 5. Spectral Hash Projection Embeddings
A built-in zero-dependency embedding system using character n-grams + random projection (Johnson-Lindenstrauss lemma). Sub-millisecond embedding with no API calls or ML models needed.

### 6. Emotional Memory
First-class emotional state tracking using a valence-arousal model. Enables mood-congruent recall ("when you're happy, you remember happy things"), empathy ("I remember you felt this way before"), and emotional trigger detection.

### 7. Importance Scoring & Noise Filtering
Messages are scored on arrival for personal revelations, life events, emotional intensity, explicit memory requests, and specificity. Noise ("lol", "hi", "pog") is rejected at the gate. Sensitive topics (grief, health, trauma) are detected and tagged so they're never surfaced casually.

### 8. Proactive Memory Surfacing
The AI doesn't just answer questions — it finds lateral connections to bring up naturally: "Oh that reminds me, didn't your friend Sarah study in Rome?" Includes returning-user detection: "Welcome back! How did that job interview go?"

### 9. Selective Forgetting
Privacy-respecting memory deletion. Users can forget by topic, person, time range, or entire session. Two modes: **suppress** (archived and recoverable) and **delete** (permanent). Includes `preview_forget()` to confirm before acting and `undo_forget()` for suppressed memories. GDPR/CCPA ready.

### 10. Cross-Session Mood Tracking
Mood snapshots are recorded at the end of each session. Over time, Cortex detects trends ("improving", "declining", "volatile"), compares the current mood to the user's baseline, and discovers topic-mood correlations ("chatting about music always cheers you up").

### 11. Belief Revision
When a new fact contradicts an old one ("favorite color is blue" → "favorite color is green"), the old belief is superseded — not deleted. Revision history is preserved, and only the latest belief appears in retrieval.

### 12. Multi-User Scaling
Per-user SQLite sharding with an LRU connection pool, memory archival (active → archived → pruned), and configurable budget enforcement. Designed for thousands of users over months of conversation.

### 13. Habit & Routine Detection
The habits layer watches for recurring patterns in conversation and activity — "you usually game on Fridays", "coffee around 9am", "calls mom every Sunday". These surface at the right moment without being asked, and fade if the pattern breaks.

### 14. Rapport Tracking
A running trust/familiarity score (`new` → `acquaintance` → `familiar` → `close`) that rises with positive interactions, self-disclosure, and session frequency. Lets the application route premium models to high-rapport users, unlock more personal topics over time, or adjust tone.

### 15. Calendar Awareness
Date-anchored facts (birthdays, anniversaries, deadlines, recurring events) are indexed by date so they surface on the right day — "today is Emma's birthday", "one week until the interview" — without manual reminders.

### 16. Pluggable Backends (Protocol-Typed)
All layers now type their dependencies against `Embedder` and `StorageBackend` Protocols from `cortex/protocols.py`. Swap in your own embedder (OpenAI, sentence-transformers, a local model) or storage backend (Postgres, Redis, custom) without touching the layers themselves.

### 17. Sub-API Namespaces
The flat 40+-method `engine.*` surface is also exposed as organized namespaces — `engine.identity.*`, `engine.mood.*`, `engine.people.*`, `engine.habits.*`, `engine.calendar.*`, `engine.rapport.*`, `engine.forgetting.*`, `engine.proactive.*`, `engine.context.*`. Both styles work; use whichever reads better for your call site.

### 18. Async API (AsyncCortexEngine)
A thin async wrapper that delegates every blocking call to a thread pool via `asyncio.to_thread()`. Drop into FastAPI, Discord bots, aiohttp — without stalling the event loop. Full `async with` lifecycle, `await AsyncCortexEngine.create(...)` factory, and sync-friendly property accessors for the sub-APIs.

## Quick Start

```python
from cortex import CortexEngine, CortexConfig, EmotionalState, EmotionalTone

# Create engine (all data stored locally in SQLite)
config = CortexConfig(user_id="alex", data_dir="./memory_data")
engine = CortexEngine(config)

# Start a conversation session
engine.start_session()

# Store messages with optional emotional context
engine.store_message("user", "My dog Max loves playing fetch!")
engine.store_message("assistant", "Max sounds like a wonderful dog!")
engine.store_message(
    "user", "He's the best! He always cheers me up after a long day.",
    emotion=EmotionalState(0.8, 0.6, EmotionalTone.JOY),
)

# End session (flushes buffer, records mood snapshot)
engine.end_session()

# Store facts directly (with automatic contradiction detection)
engine.store_fact("User has a dog named Max", category="personal")

# Recall memories (ripple retrieval)
results = engine.recall("tell me about my pets")
for r in results:
    print(f"[{r.memory.memory_type.name}] {r.memory.content}")
    print(f"  Score: {r.final_score:.3f}")

# Get formatted context for LLM prompt injection
context = engine.recall_context("tell me about my pets", max_tokens=1000)

# Smart context builder — compiles identity, facts, relationships,
# mood, and proactive suggestions into one LLM-ready prompt
full_context = engine.build_context(
    "What should we watch tonight?",
    current_emotion=EmotionalState(0.5, 0.4, EmotionalTone.JOY),
    max_tokens=3000,
    include_recent=True,  # unified, deduplicated recent conversation
    recent_limit=8,       # bounded to at most 50 turns
)

# Clean up
engine.close()
```

### Async Quick Start

For FastAPI, Discord bots, or any asyncio-native app — use `AsyncCortexEngine`:

```python
import asyncio
from cortex import AsyncCortexEngine, CortexConfig

async def main():
    async with AsyncCortexEngine(CortexConfig(user_id="alex")) as engine:
        await engine.store_message("user", "My dog Max loves playing fetch!")
        await engine.store_fact("User has a dog named Max", category="personal")

        results = await engine.recall("tell me about my pets")
        context = await engine.build_context(
            "What should we watch tonight?", max_tokens=3000,
        )
        # Sub-APIs are accessed synchronously on the wrapper:
        await engine.identity.set_trait("name", "Xode")

asyncio.run(main())
```

Every blocking call (embedding, SQLite I/O, ripple traversal) runs in a thread pool so the event loop stays responsive. The underlying `CortexEngine` is unchanged — this is a thin adapter, not a rewrite.

## Feature Examples

### AI Identity (Personality Consistency)

```python
# Set personality traits — these never decay
engine.set_identity_trait("name", "Xode")
engine.set_identity_trait("personality", "cheerful and sarcastic")
engine.set_identity_trait("favorite_game", "Minecraft")
engine.set_identity_trait("catchphrase", "That's so pog!")

# 6 months later...
engine.get_identity_trait("favorite_game")  # → "Minecraft" (unchanged)

# Get all traits formatted for LLM prompt
context = engine.get_identity_context()
# → "My personality:\n- catchphrase: That's so pog!\n- ..."
```

### Relationship Tracking (Social Graph)

```python
# Relationships are auto-extracted from conversation
engine.store_message("user", "My friend Sarah loves horror movies")
engine.store_message("user", "My sister Emma just graduated from college")

# Query the social graph
sarah = engine.get_person("Sarah")
# → {"name": "Sarah", "relationship": "friend", "category": "friend",
#     "facts": ["My friend Sarah loves horror movies"]}

family = engine.get_family()
# → [{"name": "Emma", "relationship": "sister", ...}]
```

### Proactive Memory ("That Reminds Me...")

```python
# Find lateral connections to the current conversation
suggestions = engine.suggest_memories("I'm planning a trip to Italy")
# → Might surface: "User's friend Sarah studied in Rome"
#   with reason: "involves Sarah; topic connection"

# Welcome back a returning user
followups = engine.suggest_for_returning_user(min_absence_hours=24)
# → "User mentioned job interview last session — life event worth following up on"
```

### Selective Forgetting (Privacy)

```python
# Preview what would be forgotten
preview = engine.preview_forget("my ex-girlfriend")
# → [{"summary": "User's ex is named Alice", "type": "SEMANTIC"}, ...]

# Suppress (recoverable) or delete (permanent)
result = engine.forget_topic("my ex-girlfriend", mode="suppress")
# → {"affected_count": 3, "mode": "suppress"}

# Changed your mind?
engine.undo_forget()  # Restores recently suppressed memories

# Forget a specific person
engine.forget_person("Alice", mode="delete")

# Forget a time range
engine.forget_time_range(start_time=last_tuesday, end_time=last_wednesday)
```

### Cross-Session Mood Tracking

```python
# Mood snapshots are recorded automatically at end_session()
# After multiple sessions over time:
trend = engine.get_mood_trend(days=30)
# → {"trend": "improving", "avg_valence": 0.45,
#     "detail": "Mood has been improving (baseline 0.22 → recent 0.61)"}

# Compare current mood to historical baseline
comparison = engine.compare_mood_to_baseline(
    EmotionalState(0.9, 0.7, EmotionalTone.JOY)
)
# → {"differs": True, "direction": "happier",
#     "detail": "Current mood is notably more positive than usual"}

# Discover topic-mood correlations
correlations = engine.get_topic_mood_correlations()
# → [{"topic": "music", "effect": "positive", "magnitude": 0.35}, ...]
```

### Belief Revision (Contradiction Handling)

```python
engine.store_fact("Favorite color is blue", category="preferences")
# Later...
engine.store_fact("Favorite color is green", category="preferences")
# → "blue" is superseded, "green" is current

# View the revision history
history = engine.get_belief_history("preferences")
# → [{"fact": "Favorite color is blue", "superseded": True},
#     {"fact": "Favorite color is green", "current": True}]
```

### Multi-User Scaling

```python
from cortex import CortexManager, CortexConfig

config = CortexConfig(data_dir="./user_data")
with CortexManager(config) as manager:
    # Each user gets their own isolated SQLite database
    engine = manager.get_engine("user_123")
    engine.store_message("user", "Hello!")

    # Monitor growth
    stats = engine.get_growth_stats()
    disk = manager.disk_usage()
```

### Habit & Routine Detection

```python
# Habits emerge automatically from recurring activity
engine.store_message("user", "Just finished my morning run")  # Monday
engine.store_message("user", "Back from the morning run")     # Tuesday
# ...after a few observations, the pattern is recognized

habits = engine.habits.analyze()
# → {"schedule": {"peak_hours": [21, 22]}, "weekly_pattern": {...}, ...}

# Is this an unusual time to interact?
unusual = engine.habits.is_unusual_time()
# → {"is_unusual": True, "detail": "3 AM is outside your typical hours"}

# Time-of-day topic preferences
schedule = engine.habits.get_topic_schedule()
# → [{"topic": "gaming", "preferred_hours": [20, 21, 22]}, ...]
```

### Rapport Tracking

```python
# Rapport updates automatically with each interaction
level = engine.rapport.get_level()        # "new" | "acquaintance" | "familiar" | "close"
rapport = engine.rapport.assess()         # full dict with score, components, guidance

# Use it to route models, gate personal topics, or adjust tone:
if level in ("familiar", "close"):
    model = "claude-sonnet-4-6"
else:
    model = "claude-haiku-4-5"
```

### Calendar Awareness

```python
# Dates are auto-extracted from conversation
engine.store_message("user", "Emma's birthday is March 15th")
engine.store_message("user", "I have a job interview on November 20th")

# Or add events programmatically
engine.calendar.store_event("Emma's birthday", month=3, day=15)
engine.calendar.store_event("Job interview", month=11, day=20, recurring=False)

# Surface what's relevant today / this week
today = engine.calendar.get_upcoming_events(within_days=0)
# → [{"description": "Emma's birthday", "days_until": 0, "is_today": True}]

week = engine.calendar.get_upcoming_events(within_days=7)

# Check for interaction anniversaries
anniversary = engine.calendar.check_anniversary()
# → {"milestone": "1 year", ...} or None
```

### Sub-API Namespaces

The flat method surface is also exposed as organized namespaces:

```python
# Flat style (still supported):
engine.set_identity_trait("name", "Xode")
engine.get_mood_trend(days=14)
engine.forget_topic("my ex")

# Namespaced style:
engine.identity.set_trait("name", "Xode")
engine.mood.get_trend(days=14)
engine.forgetting.forget_topic("my ex")

# Full list: identity · people · mood · habits · calendar ·
#            rapport · forgetting · proactive · context
```

### Pluggable Backends

Swap embedder or storage without changing any layer code — they type against
Protocols, not concrete classes:

```python
from cortex import CortexEngine, CortexConfig, Embedder, StorageBackend

class OpenAIEmbedder:               # implements the Embedder Protocol
    def embed(self, text: str) -> list[float]: ...
    def dim(self) -> int: ...

class PostgresBackend:               # implements the StorageBackend Protocol
    def store_memory(self, memory) -> None: ...
    def get_memory(self, memory_id: str): ...
    # ...

engine = CortexEngine(
    CortexConfig(user_id="alex"),
    embedder=OpenAIEmbedder(),
    storage=PostgresBackend(),
)
```

See `cortex/protocols.py` for the full Protocol definitions.

## Performance

Benchmarked on the demo scenario (3 conversations, 21 messages, 26 total memories):

| Operation | Average | p95 |
|-----------|---------|-----|
| store_message | 0.3ms | 1.6ms |
| store_fact | 3.4ms | 4.3ms |
| recall (ripple retrieval) | 6.1ms | 8.2ms |
| recall_context | 6.5ms | 6.5ms |
| build_context (full) | ~12ms | ~20ms |
| consolidate | 10.4ms | 10.4ms |

All retrieval well under the 1-second target for real-time conversation.

## Project Structure

```
world_of_memory/
├── cortex/                          # Main package
│   ├── engine.py                    # CortexEngine orchestrator (sync)
│   ├── async_engine.py              # AsyncCortexEngine wrapper (asyncio)
│   ├── sub_apis.py                  # Namespaced sub-API classes (9 domains)
│   ├── protocols.py                 # Embedder + StorageBackend Protocols
│   ├── types.py                     # Data models (Memory, Association, etc.)
│   ├── config.py                    # Configuration (all tunable parameters)
│   ├── importance.py                # Message importance scoring & noise filtering
│   ├── scaling.py                   # CortexManager for multi-user deployments
│   ├── storage/
│   │   ├── sqlite_backend.py        # SQLite with WAL mode, keyword index, archival
│   │   └── shard_manager.py         # Per-user database sharding with LRU pool
│   ├── embedding/
│   │   └── builtin.py               # Spectral hash projection embedder
│   ├── layers/
│   │   ├── sensory.py               # Working memory buffer + importance gating
│   │   ├── episodic.py              # Event/conversation memories
│   │   ├── semantic.py              # Fact/knowledge memories + belief revision
│   │   ├── emotional.py             # Emotional associations + mood-congruent recall
│   │   ├── identity.py              # AI personality traits (never decay)
│   │   ├── relationship.py          # Social graph extraction from natural language
│   │   ├── proactive.py             # Proactive memory surfacing ("reminds me...")
│   │   ├── forgetting.py            # Selective forgetting (suppress/delete)
│   │   ├── mood_tracker.py          # Cross-session mood trend tracking
│   │   ├── habits.py                # Recurring routine detection
│   │   ├── rapport.py               # Relationship depth scoring
│   │   ├── calendar_aware.py        # Date-anchored facts and reminders
│   │   └── context_namespace.py     # Memory namespace + privacy mode management
│   ├── graph/
│   │   └── associations.py          # Association graph + traversal
│   ├── consolidation/
│   │   └── consolidator.py          # Memory consolidation pipeline
│   ├── retrieval/
│   │   └── ripple.py                # Ripple retrieval algorithm
│   └── utils/
│       ├── text.py                  # Text processing utilities
│       └── timing.py                # Performance measurement
├── examples/
│   └── companion_demo.py            # Interactive demo
├── tests/
│   └── test_engine.py               # Full deterministic test suite
├── pyproject.toml                   # Packaging (pip install -e .)
├── requirements.txt                 # Zero required dependencies
└── setup.py
```

## Configuration

All parameters are tunable via `CortexConfig`:

```python
from cortex import CortexConfig

config = CortexConfig(
    user_id="alex",
    data_dir="./memory_data",
)

# Tune subsystems via nested config objects:
# config.storage     — DB path, WAL mode, max memories
# config.embedding   — Vector dimensions, n-gram range, hash features
# config.decay       — Decay rates, reinforcement bonus, prune interval
# config.retrieval   — Max results, ripple depth, score weights
# config.consolidation — Cluster thresholds, auto-consolidate interval
# config.graph       — Association limits, temporal window
# config.sensory     — Buffer size, summary threshold
# config.scale       — Sharding, memory budgets, archival thresholds
```

## Requirements

- Python 3.10+
- **Zero required dependencies** — everything is pure Python + stdlib (SQLite3)
- Optional extras (via `pyproject.toml`):
  - `pip install -e .[transformers]` — sentence-transformers for higher-quality embeddings
  - `pip install -e .[fast]` — numpy for faster vector ops

## Installation

```bash
# Editable install from the owner-maintained source tree
uv pip install -e .

# Until Cortex 0.5 is published, consumers should install this repository by
# explicit local path or owner Git URL. Do not resolve `cortex-memory` by name
# from the public index; that name currently belongs to an unrelated project.
uv pip install -e ../Cortex_Long-term-memory
```

## Running Tests

```bash
python -m unittest discover -s tests -v  # zero network calls
```

## Running the Demo

```bash
python examples/companion_demo.py
```

## Contributing

Contributions are welcome! Whether it's bug reports, feature requests, documentation improvements, or code submissions, please feel free to:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature-name`)
3. Commit your changes (`git commit -m 'Add your feature'`)
4. Push to the branch (`git push origin feature/your-feature-name`)
5. Open a Pull Request

Please ensure:
- Code follows the existing style and conventions
- All tests pass (`pytest tests/ -v`)
- New features include tests
- Documentation is updated as needed

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
