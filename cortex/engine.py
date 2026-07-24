"""
CortexEngine — The Orchestrator

This is the main entry point for the Cortex memory system.
It wires together all the layers, manages the lifecycle,
and provides a clean API for the AI companion to use.

Think of it as the "thalamus" — routing information between
all the specialized brain regions.
"""

from __future__ import annotations

import logging
import re
import time
import uuid
from collections import deque
from functools import cached_property
from typing import Any

from .config import CortexConfig
from .types import (
    ConversationTurn, EmotionalState, EmotionalTone,
    Memory, MemoryType, RetrievalResult,
)
from .storage.sqlite_backend import SQLiteBackend
from .embedding.builtin import BuiltinEmbedder
from .layers.sensory import SensoryBuffer
from .layers.episodic import EpisodicLayer
from .layers.semantic import SemanticLayer
from .layers.emotional import EmotionalLayer
from .layers.identity import IdentityLayer
from .layers.relationship import RelationshipTracker
from .layers.proactive import ProactiveMemory
from .layers.forgetting import SelectiveForgetting
from .layers.mood_tracker import MoodTracker
from .layers.habits import HabitTracker
from .layers.context_namespace import ContextNamespace
from .layers.rapport import RapportTracker
from .layers.calendar_aware import CalendarAwareness
from .graph.associations import AssociationGraph
from .consolidation.consolidator import MemoryConsolidator
from .protocols import Embedder, StorageBackend
from .retrieval.ripple import RippleRetriever
from .sub_apis import (
    IdentityAPI, PeopleAPI, MoodAPI, HabitsAPI, CalendarAPI,
    ForgettingAPI, ProactiveAPI, RapportAPI, ContextAPI,
)
from .utils.timing import timer, PerformanceTracker
from .utils.ambient import is_ambient_memory, text_contains_ambient_marker


class CortexEngine:
    """The main interface to the Cortex memory system.

    Provides high-level methods for:
    - Storing conversation messages
    - Recalling relevant memories
    - Managing memory lifecycle
    - Getting user profiles and insights

    Designed for real-time use in an entertainment AI companion.
    All retrieval operations target sub-second response times.
    """

    def __init__(
        self,
        config: CortexConfig | None = None,
        *,
        storage: StorageBackend | None = None,
        embedder: Embedder | None = None,
        ner=None,
        emotion_detector=None,
        llm=None,
    ) -> None:
        self.config = config or CortexConfig()
        self._perf = PerformanceTracker()
        self._injected_ner = ner
        self._emotion_detector = emotion_detector or self._create_emotion_detector(self.config)
        self._llm = llm

        # Initialize storage — use injected backend or create default SQLite
        if storage is not None:
            if not isinstance(storage, StorageBackend):
                raise TypeError(
                    f"storage must implement the StorageBackend protocol, "
                    f"got {type(storage).__name__}"
                )
            self._storage = storage
        else:
            db_path = self.config.resolve_db_path()
            self._storage = SQLiteBackend(
                db_path=db_path,
                wal_mode=self.config.storage.wal_mode,
                max_cache_embeddings=self.config.storage.max_cache_embeddings,
            )

        # Initialize embedding — use injected embedder or create from config
        if embedder is not None:
            if not isinstance(embedder, Embedder):
                raise TypeError(
                    f"embedder must implement the Embedder protocol, "
                    f"got {type(embedder).__name__}"
                )
            self._embedder = embedder
        else:
            self._embedder = self._create_embedder(self.config)

        # Restore IDF state from previous runs (prevents embedding drift)
        idf_state = self._storage.load_embedder_state()
        if idf_state:
            self._embedder.set_idf_state(idf_state)

        self._check_embedder_migration()
        self._init_layers()

    def _init_layers(self) -> None:
        """Initialize all memory layers, graph, consolidation, and retrieval.

        Shared by __init__ and _from_backend to avoid duplication.
        Assumes self.config, self._storage, self._embedder, and self._perf
        are already set.
        """
        config = self.config

        # NER (optional — None when spaCy isn't installed or disabled)
        self._ner = getattr(self, "_injected_ner", None) or self._create_ner(config)

        # Memory layers
        self._sensory = SensoryBuffer(
            max_size=config.sensory.max_buffer_size,
            summary_threshold=config.sensory.summary_threshold,
            default_decay_rate=config.decay.default_decay_rate,
            reinforcement_bonus=config.decay.reinforcement_bonus,
        )
        self._episodic = EpisodicLayer(self._storage, self._embedder)
        self._semantic = SemanticLayer(self._storage, self._embedder)
        self._emotional = EmotionalLayer(self._storage)
        self._identity = IdentityLayer(self._storage, self._embedder)
        self._relationships = RelationshipTracker(
            self._storage, self._embedder, ner=self._ner,
        )
        self._proactive = ProactiveMemory(
            self._storage, self._embedder,
            relationship_tracker=self._relationships,
        )
        self._forgetting = SelectiveForgetting(self._storage, self._embedder)
        self._mood_tracker = MoodTracker(self._storage)
        self._habits = HabitTracker(self._storage)
        self._context_ns = ContextNamespace()
        self._rapport = RapportTracker(self._storage)
        self._calendar = CalendarAwareness(self._storage, self._embedder)
        self._people_cache: list[dict] | None = None
        self._people_patterns: list[tuple[re.Pattern, dict]] = []
        self._recent_memories_ring: deque[Memory] = deque(maxlen=30)
        self._recent_ring_max = 30
        self._idf_save_counter = 0
        self._idf_save_interval = 20

        # Association graph
        self._graph = AssociationGraph(
            storage=self._storage,
            max_associations_per_memory=config.graph.max_associations_per_memory,
            auto_associate_threshold=config.graph.auto_associate_threshold,
            temporal_window_seconds=config.graph.temporal_window_seconds,
        )

        # Consolidation (with feedback loop to identity/relationships)
        llm = getattr(self, "_llm", None)
        if llm is not None and not config.consolidation.use_llm:
            llm = None
        self._consolidator = MemoryConsolidator(
            storage=self._storage,
            embedder=self._embedder,
            semantic_layer=self._semantic,
            similarity_threshold=config.consolidation.similarity_threshold,
            min_cluster_size=config.consolidation.min_episodes_to_consolidate,
            max_cluster_size=config.consolidation.max_cluster_size,
            relationship_tracker=self._relationships,
            identity_layer=self._identity,
            min_prune_strength=config.decay.minimum_strength,
            ner=self._ner,
            llm=llm,
            llm_max_cluster_chars=config.consolidation.llm_max_cluster_tokens * 4,
        )

        # Retrieval
        self._retriever = RippleRetriever(
            storage=self._storage,
            embedder=self._embedder,
            episodic=self._episodic,
            semantic=self._semantic,
            emotional=self._emotional,
            graph=self._graph,
            identity=self._identity,
            context_ns=self._context_ns,
            max_results=config.retrieval.max_results,
            max_ripple_depth=config.retrieval.max_ripple_depth,
            ripple_decay=config.retrieval.ripple_decay_factor,
            candidates_per_layer=config.retrieval.candidates_per_layer,
            w_relevance=config.retrieval.w_relevance,
            w_strength=config.retrieval.w_strength,
            w_emotional=config.retrieval.w_emotional,
            w_association=config.retrieval.w_association,
        )

        # Session management
        self._current_session: str = ""

    # ========== Sub-API Properties ==========
    # Organized access: engine.identity.set_trait(...) etc.
    # Flat methods below still work for backward compatibility.

    @cached_property
    def identity(self) -> IdentityAPI:
        return IdentityAPI(self._identity, self.config)

    @cached_property
    def people(self) -> PeopleAPI:
        return PeopleAPI(self._relationships, self._emotional, self.config)

    @cached_property
    def mood(self) -> MoodAPI:
        return MoodAPI(self._mood_tracker, self._emotional, self.config)

    @cached_property
    def habits(self) -> HabitsAPI:
        return HabitsAPI(self._habits, self.config)

    @cached_property
    def calendar(self) -> CalendarAPI:
        return CalendarAPI(self._calendar, self.config)

    @cached_property
    def forgetting(self) -> ForgettingAPI:
        return ForgettingAPI(self._forgetting, self.config)

    @cached_property
    def proactive(self) -> ProactiveAPI:
        return ProactiveAPI(self._proactive, self._mood_tracker, self.config)

    @cached_property
    def rapport(self) -> RapportAPI:
        return RapportAPI(self._rapport, self.config)

    @cached_property
    def context(self) -> ContextAPI:
        return ContextAPI(self._context_ns)

    @classmethod
    def _from_backend(
        cls,
        config: CortexConfig,
        storage: StorageBackend,
        embedder: Embedder | None = None,
        ner=None,
        emotion_detector=None,
        llm=None,
    ) -> CortexEngine:
        """Create an engine using a pre-existing storage backend.

        Used by CortexManager for per-user sharding — the ShardManager
        provides the backend, so we skip creating a new one.
        """
        engine = object.__new__(cls)
        engine.config = config
        engine._perf = PerformanceTracker()
        engine._injected_ner = ner
        engine._emotion_detector = emotion_detector or cls._create_emotion_detector(config)
        engine._llm = llm

        if not isinstance(storage, StorageBackend):
            raise TypeError(
                f"storage must implement the StorageBackend protocol, "
                f"got {type(storage).__name__}"
            )
        engine._storage = storage

        if embedder is not None:
            if not isinstance(embedder, Embedder):
                raise TypeError(
                    f"embedder must implement the Embedder protocol, "
                    f"got {type(embedder).__name__}"
                )
            engine._embedder = embedder
        else:
            engine._embedder = cls._create_embedder(config)
        idf_state = storage.load_embedder_state()
        if idf_state:
            engine._embedder.set_idf_state(idf_state)

        engine._check_embedder_migration()
        engine._init_layers()
        return engine

    # ========== Session Management ==========

    def start_session(self, session_id: str | None = None) -> str:
        """Start a new conversation session.

        Returns the session ID.
        """
        sid = session_id or uuid.uuid4().hex[:12]
        self._current_session = sid
        self._sensory.start_session(sid)
        self._rapport.invalidate_cache(self.config.user_id)
        self._people_cache = None
        # Seed the recent-memories ring from DB once per session
        self._recent_memories_ring = deque(
            self._storage.get_recent_memories(
                user_id=self.config.user_id, limit=self._recent_ring_max,
            ),
            maxlen=self._recent_ring_max,
        )
        return sid

    def end_session(self) -> list[Memory]:
        """End the current session and flush the sensory buffer to long-term memory."""
        if not self._current_session:
            return []

        buffered_turns = self._sensory.get_buffered_turns()

        memories = self._sensory.flush_all()

        # Batch-embed all memories up front (5-10x faster with transformers)
        if memories:
            self._episodic.pre_embed_batch(memories)

        stored = []
        for mem in memories:
            mem.user_id = self.config.user_id
            self._context_ns.tag_memory(mem)
            mem = self._episodic.store(mem)
            self._auto_associate(mem)
            stored.append(mem)

        # Create emotional markers for emotionally significant turns
        # that weren't already captured during real-time processing.
        # Skip turns that were immediately encoded — store_message()
        # already created their emotional markers.
        for turn in buffered_turns:
            if turn.metadata.get("immediate_encode"):
                continue
            if turn.emotion.intensity() > 0.3:
                self._emotional.store_emotional_marker(
                    content=turn.content,
                    emotion=turn.emotion,
                    user_id=self.config.user_id,
                    session_id=turn.session_id,
                )

        # Record mood snapshot for cross-session trend tracking.
        # Use full emotional arc and session contents (which include
        # flushed turns), so long sessions don't lose early data.
        emotional_arc = self._sensory.get_emotional_arc()
        session_turns_content = self._sensory.get_session_contents()
        if emotional_arc or session_turns_content:
            self._mood_tracker.record_session_mood(
                session_id=self._current_session,
                turns_content=session_turns_content,
                emotions=emotional_arc or [t.emotion for t in buffered_turns],
                user_id=self.config.user_id,
            )

        # Auto-consolidate if enough time has passed
        if self.config.consolidation.auto_consolidate:
            if self._consolidator.should_consolidate(
                self.config.consolidation.consolidation_interval_hours
            ):
                self._consolidator.consolidate(user_id=self.config.user_id)

        # Persist IDF state so embedding quality survives crashes
        self._storage.save_embedder_state(self._embedder.get_idf_state())

        self._rapport.invalidate_cache(self.config.user_id)
        self._people_cache = None
        self._current_session = ""
        return stored

    # ========== Message Storage ==========

    def store_message(
        self,
        role: str,
        content: str,
        emotion: EmotionalState | None = None,
        metadata: dict | None = None,
    ) -> Memory | None:
        """Store a conversation message.

        This is the primary method for feeding data into Cortex.
        Messages flow through the sensory buffer, which decides
        when and how to encode them into long-term memory.

        Args:
            role: "user" or "assistant"
            content: The message text
            emotion: Optional emotional state of the message
            metadata: Optional additional metadata

        Returns:
            A Memory if the message was immediately encoded, None if buffered.
        """
        if not self._current_session:
            self.start_session()

        with timer("store_message") as t:
            if emotion is None and self._emotion_detector is not None:
                emotion = self._emotion_detector.detect(content)

            turn = ConversationTurn(
                role=role,
                content=content,
                session_id=self._current_session,
                emotion=emotion or EmotionalState(),
                metadata=metadata or {},
            )

            # Add to sensory buffer — it decides if this needs immediate encoding.
            # The noise filter runs inside add_turn and sets metadata.
            immediate_memory = self._sensory.add_turn(turn)

            # Auto-extract relationships and dates from user messages,
            # but skip noise ("lol", "hi") — add_turn marks noise via
            # metadata before returning None.
            is_noise = turn.metadata.get("importance_signals") == ["noise"]
            is_ambient = bool(turn.metadata.get("ambient"))
            if role == "user" and not is_noise and not is_ambient:
                self._relationships.extract_and_store(
                    content, user_id=self.config.user_id,
                )
                self._people_cache = None
                self._calendar.extract_and_store_dates(
                    content, user_id=self.config.user_id,
                )

            if immediate_memory:
                immediate_memory.user_id = self.config.user_id
                # Tag with active context namespace
                self._context_ns.tag_memory(immediate_memory)
                immediate_memory = self._episodic.store(immediate_memory)
                self._auto_associate(immediate_memory)

                # Store emotional marker if emotionally significant
                if not is_ambient and emotion and emotion.intensity() > 0.3:
                    self._emotional.store_emotional_marker(
                        content=content,
                        emotion=emotion,
                        user_id=self.config.user_id,
                        session_id=self._current_session,
                    )

        self._perf.record("store_message", t["elapsed_ms"])

        # Periodic IDF save to reduce data loss on crash
        self._idf_save_counter += 1
        if self._idf_save_counter >= self._idf_save_interval:
            self._storage.save_embedder_state(self._embedder.get_idf_state())
            self._idf_save_counter = 0

        return immediate_memory

    def store_fact(
        self,
        fact: str,
        category: str = "",
        tags: set[str] | None = None,
    ) -> Memory:
        """Directly store a semantic fact (bypasses episodic layer).

        Use this for explicitly stated facts like:
        "My name is Alex"
        "I'm allergic to peanuts"
        """
        with timer("store_fact") as t:
            mem = self._semantic.store_fact(
                fact=fact,
                category=category,
                user_id=self.config.user_id,
                tags=tags,
            )
            self._context_ns.tag_memory(mem)
            self._auto_associate(mem)

        self._perf.record("store_fact", t["elapsed_ms"])
        return mem

    # ========== Memory Retrieval ==========

    def recall(
        self,
        query: str,
        current_emotion: EmotionalState | None = None,
        max_results: int | None = None,
    ) -> list[RetrievalResult]:
        """Recall relevant memories for a query.

        This is the main retrieval method. Uses the ripple retrieval
        algorithm to find not just directly relevant memories, but
        also associated ones.

        Rapport-aware: memories with disclosure depth exceeding the
        current rapport level are automatically filtered out. A new
        user won't see intimate memories from prior sessions.

        Habit-aware: memories matching topics the user typically discusses
        at the current time of day get a score boost, making retrieval
        feel naturally attuned to the user's rhythms.

        Args:
            query: The query text (usually the user's latest message)
            current_emotion: Current emotional context for mood-congruent recall
            max_results: Override the default max results

        Returns:
            List of RetrievalResult sorted by final_score (descending).
        """
        rapport_level = self._rapport.get_rapport_level(
            user_id=self.config.user_id,
        )
        topic_boosts = self._habits.get_current_topic_boosts(
            user_id=self.config.user_id,
        )

        with timer("recall", warn_ms=2000) as t:
            results = self._retriever.recall(
                query=query,
                user_id=self.config.user_id,
                current_emotion=current_emotion,
                max_results=max_results,
                rapport_level=rapport_level,
                topic_boosts=topic_boosts,
            )

        self._perf.record("recall", t["elapsed_ms"])
        return [
            result for result in results
            if not is_ambient_memory(result.memory)
        ]

    def recall_context(
        self,
        query: str,
        current_emotion: EmotionalState | None = None,
        max_tokens: int = 2000,
    ) -> str:
        """Recall memories formatted as context text for an LLM prompt.

        Convenience method that returns a formatted string ready to be
        injected into a conversation prompt. Uses the engine's recall()
        so rapport-gated filtering and habit-based topic boosts apply.
        """
        with timer("recall_context", warn_ms=2000) as t:
            results = self.recall(
                query=query,
                current_emotion=current_emotion,
                max_results=15,
            )
            context = self._retriever.format_results_as_context(
                results, max_tokens=max_tokens,
            )

        self._perf.record("recall_context", t["elapsed_ms"])
        return context

    # ========== Temporal Retrieval ==========

    def recall_time_window(
        self,
        start_time: float | None = None,
        end_time: float | None = None,
        limit: int = 20,
        memory_type: MemoryType | None = None,
    ) -> list[Memory]:
        """Recall memories from a specific time window.

        For "what did we talk about last week?" type queries.
        """
        if memory_type is None:
            memories = self._storage.search_by_time_window(
                user_id=self.config.user_id,
                start_time=start_time,
                end_time=end_time,
                limit=limit,
            )
            return [
                memory for memory in memories
                if not is_ambient_memory(memory)
            ][:limit]
        try:
            memories = self._storage.search_by_time_window(
                user_id=self.config.user_id,
                start_time=start_time,
                end_time=end_time,
                limit=limit,
                memory_type=memory_type,
            )
            return [
                memory for memory in memories
                if not is_ambient_memory(memory)
            ][:limit]
        except TypeError as exc:
            if "memory_type" not in str(exc):
                raise
            # Backward compatibility for third-party backends implementing
            # the pre-0.5 protocol: scan a bounded window and filter locally.
            fallback_limit = min(max(limit * 10, 200), 1000)
            memories = self._storage.search_by_time_window(
                user_id=self.config.user_id,
                start_time=start_time,
                end_time=end_time,
                limit=fallback_limit,
            )
            return [
                memory for memory in memories
                if (memory.memory_type == memory_type
                    and not is_ambient_memory(memory))
            ][:limit]

    def recall_session(self, session_id: str) -> list[Memory]:
        """Recall all memories from a specific conversation session."""
        return [
            memory for memory in self._storage.get_memories_by_session(
                session_id=session_id, user_id=self.config.user_id,
            )
            if not is_ambient_memory(memory)
        ]

    def get_session_history(self, limit: int = 50) -> list[dict]:
        """Get chronological list of past conversation sessions.

        Each entry has session_id, started_at, ended_at, memory_count.
        Useful for "Remember our last conversation?" type queries.
        """
        return self._storage.get_session_history(
            user_id=self.config.user_id, limit=limit,
        )

    def get_belief_history(self, category: str) -> list[dict]:
        """Get the revision history of beliefs in a category.

        Shows how the AI's understanding of a topic changed over time.
        Useful for "What did I used to think about X?" type queries.
        """
        return self._semantic.get_belief_history(
            category=category, user_id=self.config.user_id,
        )

    # ========== User Profile ==========

    def get_user_profile(self) -> dict[str, list[str]]:
        """Get a structured profile of what Cortex knows about the user.

        Only returns CURRENT beliefs — superseded facts are excluded.
        """
        return self._semantic.get_user_profile(user_id=self.config.user_id)

    # ========== AI Identity ==========

    def set_identity_trait(
        self, trait_name: str, trait_value: str, category: str = "personality",
    ) -> Memory:
        """Set an AI personality trait (never decays).

        Examples:
            engine.set_identity_trait("name", "Xode")
            engine.set_identity_trait("favorite_game", "Minecraft")
            engine.set_identity_trait("catchphrase", "That's so pog!")
        """
        return self._identity.set_trait(
            trait_name, trait_value, category, user_id=self.config.user_id,
        )

    def get_identity_trait(self, trait_name: str) -> str | None:
        """Get the current value of an AI personality trait."""
        return self._identity.get_trait(trait_name, user_id=self.config.user_id)

    def get_all_identity_traits(self) -> dict[str, str]:
        """Get all AI personality traits as {name: value}."""
        return self._identity.get_all_traits(user_id=self.config.user_id)

    def get_identity_context(self) -> str:
        """Get formatted identity string for LLM prompt injection."""
        return self._identity.get_identity_context(user_id=self.config.user_id)

    def get_emotional_profile(self) -> dict[str, float]:
        """Get the user's emotional profile (distribution over tones)."""
        return self._emotional.get_emotional_profile(user_id=self.config.user_id)

    # ========== Relationships ==========

    def get_person(self, name: str) -> dict | None:
        """Get everything known about a person the user mentioned."""
        return self._relationships.get_person(name, user_id=self.config.user_id)

    def get_all_people(self) -> list[dict]:
        """Get all people the user has mentioned."""
        return self._relationships.get_all_people(user_id=self.config.user_id)

    def get_family(self) -> list[dict]:
        """Get the user's mentioned family members."""
        return self._relationships.get_people_by_category("family", user_id=self.config.user_id)

    def get_stale_relationships(self, days: float = 90) -> list[dict]:
        """Get people the user hasn't mentioned in a while.

        "You haven't mentioned Sarah in a few months — how's she doing?"
        Returns people not mentioned in the last `days` days.
        """
        return self._relationships.get_stale_relationships(
            days=days, user_id=self.config.user_id,
        )

    def get_emotional_triggers(self, tone: EmotionalTone) -> list[str]:
        """Get topics that tend to trigger a specific emotion."""
        return self._emotional.detect_triggers(tone, user_id=self.config.user_id)

    # ========== Proactive Memory ==========

    def suggest_memories(
        self,
        current_content: str,
        current_emotion: EmotionalState | None = None,
        limit: int = 3,
    ) -> list[dict]:
        """Suggest memories the AI could proactively bring up.

        "Oh that reminds me, didn't your friend Sarah study in Rome?"
        Different from recall: finds lateral connections, not direct answers.

        Mood-aware: when the user's recent mood trend is declining or
        volatile, sensitive and negative memories are automatically
        suppressed to avoid tone-deaf surfacing.

        Returns list of suggestion dicts with memory, reason, and score.
        """
        # Fetch recent mood trend to gate sensitive suggestions
        trend = self._mood_tracker.get_mood_trend(
            user_id=self.config.user_id, days=14,
        )
        mood_trend = trend.get("trend")

        return self._proactive.suggest(
            current_content=current_content,
            user_id=self.config.user_id,
            limit=limit,
            current_emotion=current_emotion,
            mood_trend=mood_trend,
        )

    def suggest_for_returning_user(
        self, limit: int = 3, min_absence_hours: float = 24,
    ) -> list[dict]:
        """Suggest follow-up topics for a returning user.

        "Welcome back! How did that job interview go?"
        Finds the most interesting unresolved topics from past sessions.
        Mood-aware: suppresses negative/sensitive topics during declining mood.
        """
        trend = self._mood_tracker.get_mood_trend(
            user_id=self.config.user_id, days=14,
        )
        return self._proactive.suggest_for_returning_user(
            user_id=self.config.user_id,
            limit=limit,
            min_absence_hours=min_absence_hours,
            mood_trend=trend.get("trend"),
        )

    # ========== Selective Forgetting ==========

    def forget_topic(
        self, topic: str, mode: str = "suppress",
    ) -> dict:
        """Forget all memories related to a topic.

        "Forget what I told you about my job search"
        Mode: "suppress" (recoverable) or "delete" (permanent).
        """
        return self._forgetting.forget_topic(
            topic=topic, user_id=self.config.user_id, mode=mode,
        )

    def forget_person(
        self, person_name: str, mode: str = "suppress",
    ) -> dict:
        """Forget everything about a specific person.

        "Forget everything about my ex Sarah"
        """
        return self._forgetting.forget_person(
            person_name=person_name, user_id=self.config.user_id, mode=mode,
        )

    def forget_time_range(
        self, start_time: float, end_time: float, mode: str = "suppress",
    ) -> dict:
        """Forget memories from a time range.

        "Forget our conversation last Tuesday"
        """
        return self._forgetting.forget_time_range(
            start_time=start_time, end_time=end_time,
            user_id=self.config.user_id, mode=mode,
        )

    def undo_forget(self) -> dict:
        """Undo the last suppression (restore recently suppressed memories)."""
        return self._forgetting.undo_forget(user_id=self.config.user_id)

    def preview_forget(self, topic: str) -> list[dict]:
        """Preview what would be forgotten without actually doing it."""
        return self._forgetting.preview_forget(
            topic=topic, user_id=self.config.user_id,
        )

    # ========== Mood Tracking ==========

    def get_mood_trend(self, days: int = 30) -> dict:
        """Get the user's mood trend over the last N days.

        Returns trend direction (improving/declining/stable/volatile),
        averages, and a human-readable description.
        """
        return self._mood_tracker.get_mood_trend(
            user_id=self.config.user_id, days=days,
        )

    def compare_mood_to_baseline(
        self, current_emotion: EmotionalState,
    ) -> dict:
        """Compare current emotion to the user's historical baseline.

        "You seem happier than usual today!"
        Returns whether mood differs from baseline and in what direction.
        """
        return self._mood_tracker.compare_to_baseline(
            current_emotion=current_emotion, user_id=self.config.user_id,
        )

    def get_topic_mood_correlations(self) -> list[dict]:
        """Find topics that correlate with positive or negative mood.

        "Chatting about music always cheers you up!"
        """
        return self._mood_tracker.get_topic_mood_correlations(
            user_id=self.config.user_id,
        )

    # ========== Behavioral Habits ==========

    def analyze_habits(self) -> dict:
        """Analyze the user's behavioral patterns.

        Returns schedule (hour-of-day), weekly pattern (day-of-week),
        visit frequency, and topic-time correlations.
        "You usually show up around 10 PM."
        """
        return self._habits.analyze_habits(user_id=self.config.user_id)

    def is_unusual_time(self) -> dict:
        """Check if the current interaction time is unusual.

        "You're here at 3 AM — can't sleep?"
        Returns whether this is an unusual time with context.
        """
        return self._habits.is_unusual_time(user_id=self.config.user_id)

    def detect_frequency_change(self, recent_days: int = 14) -> dict:
        """Detect if the user's visit frequency has changed.

        "You've been coming around more often lately!"
        """
        return self._habits.detect_frequency_change(
            user_id=self.config.user_id, recent_days=recent_days,
        )

    def get_topic_schedule(self) -> list[dict]:
        """Find time-of-day preferences for different topics.

        "You usually talk about work in the evening but gaming late at night."
        """
        return self._habits.get_topic_schedule(user_id=self.config.user_id)

    # ========== Context Namespaces ==========

    def set_context(self, namespace: str) -> None:
        """Set the active memory namespace.

        Separates real-world memories from fictional/game/public/private contexts.

        Args:
            namespace: e.g. "real", "fiction:my_novel", "game:minecraft",
                       "public", "private"
        """
        self._context_ns.set_active(namespace)

    def get_context(self) -> str:
        """Get the currently active namespace."""
        return self._context_ns.active

    def set_privacy_mode(self, mode: str) -> None:
        """Set privacy filtering mode.

        In "public" mode, private memories are hidden from recall.
        In "private" mode, everything is accessible.
        """
        self._context_ns.set_privacy_mode(mode)

    # ========== Rapport / Trust ==========

    def get_rapport(self) -> dict:
        """Assess the current rapport level with the user.

        Returns score (0-1), level (new/acquaintance/familiar/close),
        component breakdown, and tone-calibration guidance.
        """
        return self._rapport.assess_rapport(user_id=self.config.user_id)

    def get_rapport_level(self) -> str:
        """Quick rapport check: 'new', 'acquaintance', 'familiar', 'close'."""
        return self._rapport.get_rapport_level(user_id=self.config.user_id)

    def get_disclosure_history(self) -> list[dict]:
        """Timeline of how the user's trust has deepened over time.

        Shows when they first shared interests, personal details,
        relationships, and vulnerable topics.
        """
        return self._rapport.get_disclosure_history(user_id=self.config.user_id)

    # ========== Calendar Awareness ==========

    def store_event(
        self,
        title: str,
        month: int,
        day: int,
        recurring: bool = True,
        event_type: str = "custom",
    ) -> Memory | None:
        """Programmatically store a calendar event.

        Args:
            title: Event description (e.g. "Emma's birthday")
            month: Month number (1-12)
            day: Day of month (1-31)
            recurring: Whether this repeats yearly
            event_type: Event category (e.g. "birthday", "custom")
        """
        return self._calendar.store_event(
            title=title, month=month, day=day,
            user_id=self.config.user_id,
            recurring=recurring, event_type=event_type,
        )

    def get_upcoming_events(self, within_days: int = 7) -> list[dict]:
        """Check for upcoming birthdays, events, and anniversaries.

        "Hey, isn't your birthday tomorrow?"
        """
        return self._calendar.get_upcoming_events(
            user_id=self.config.user_id, within_days=within_days,
        )

    def check_anniversary(self) -> dict | None:
        """Check if today is near a milestone anniversary.

        "It's been exactly one year since we first talked!"
        Returns milestone info if within range, None otherwise.
        """
        return self._calendar.check_first_anniversary(user_id=self.config.user_id)

    def get_todays_activities(self) -> list[str]:
        """Check if today matches any recurring weekly events.

        "It's Friday — movie night!"
        """
        return self._calendar.is_recurring_day(user_id=self.config.user_id)

    # ========== Smart Context Builder ==========

    def build_context(
        self,
        query: str,
        current_emotion: EmotionalState | None = None,
        max_tokens: int = 3000,
        include_proactive: bool = True,
        include_recent: bool = False,
        recent_limit: int = 8,
    ) -> str:
        """Build a comprehensive memory context for LLM prompting.

        Unlike recall_context() which just returns matching memories,
        this compiles ALL relevant memory types into one coherent context:
        - AI identity traits (who am I?)
        - User profile facts (who is the user?)
        - Bounded recent addressed turns (what happened just now?)
        - Relationship info for mentioned people
        - Relevant episodic memories (what happened before?)
        - Emotional context (how is the user feeling?)
        - Mood trend (how have they been feeling lately?)
        - Proactive suggestions (what could I bring up?)

        Prioritized, deduplicated, and trimmed to fit within the token budget.
        Ambient observations are retained in storage but never emitted here.
        """
        max_chars = max(0, max_tokens * 4)  # ~4 chars per token
        if max_chars < len("[Memory context:]"):
            return ""

        with timer("build_context", warn_ms=3000) as t:
            sections: list[tuple[str, str, int]] = []  # (label, content, priority)
            selected_memory_lines: set[str] = set()

            def context_line_key(line: str) -> str:
                normalized = line.strip().casefold()
                if normalized.startswith("- "):
                    normalized = normalized[2:].lstrip()
                if normalized.startswith(("user:", "assistant:")):
                    normalized = normalized.split(":", 1)[1].lstrip()
                return " ".join(normalized.split())

            def is_ambient_line(line: str) -> bool:
                return text_contains_ambient_marker(line)

            def memory_has_ambient(memory: Memory) -> bool:
                return is_ambient_memory(memory)

            def safe_memory_content(memory: Memory) -> str:
                if memory_has_ambient(memory):
                    return ""
                return memory.summary or memory.content[:150]

            # Pre-fetch shared data to avoid redundant DB queries.
            # recall() internally fetches rapport_level and topic_boosts,
            # and suggest_memories() fetches mood_trend — cache them here.
            rapport = self._rapport.assess_rapport(user_id=self.config.user_id)
            rapport_level = rapport.get("level", "new")
            mood_trend = self._mood_tracker.get_mood_trend(
                user_id=self.config.user_id, days=14,
            )
            topic_boosts = self._habits.get_current_topic_boosts(
                user_id=self.config.user_id,
            )

            # 1. AI Identity (highest priority — always include)
            identity = self.get_identity_context()
            if identity:
                sections.append(("Identity", identity, 100))

            # 2. User profile facts
            profile = self.get_user_profile()
            profile_lines: list[str] = []
            if profile:
                for category, facts in profile.items():
                    for fact in facts[:5]:
                        profile_lines.append(f"- {fact}")

            # 3. Select recent turns before semantic memories so an
            # overlapping retrieval result cannot displace explicit recency.
            newest_lines: list[str] = []
            recent_line_keys: set[str] = set()
            recent_limit = max(0, min(recent_limit, 50))
            if include_recent and recent_limit > 0:
                recent_memories = self.recall_time_window(
                    limit=recent_limit * 4,
                    memory_type=MemoryType.EPISODIC,
                )
                sessions: dict[str, list[Memory]] = {}
                for memory in recent_memories:
                    if (memory.memory_type != MemoryType.EPISODIC
                            or memory_has_ambient(memory)):
                        continue
                    session_key = memory.session_id or memory.id
                    sessions.setdefault(session_key, []).append(memory)

                ordered_sessions = sorted(
                    sessions.values(),
                    key=lambda memories: max(m.created_at for m in memories),
                    reverse=True,
                )
                for memories in ordered_sessions:
                    # Immediate-encode records may duplicate a line already
                    # present in a consolidated segment. Drop only those exact
                    # duplicates before applying timestamp order; a newer
                    # unique single turn must still outrank an older segment.
                    consolidated_line_keys = {
                        context_line_key(line)
                        for memory in memories
                        if len(memory.content.splitlines()) > 1
                        for line in memory.content.splitlines()
                        if context_line_key(line)
                    }
                    memories = [
                        memory for memory in memories
                        if (len(memory.content.splitlines()) > 1
                            or context_line_key(memory.content)
                            not in consolidated_line_keys)
                    ]
                    memories.sort(
                        key=lambda memory: memory.created_at,
                        reverse=True,
                    )
                    for memory in memories:
                        for line in reversed(memory.content.splitlines()):
                            content = line.strip()
                            if is_ambient_line(content):
                                continue
                            normalized = context_line_key(content)
                            if not normalized or normalized in recent_line_keys:
                                continue
                            recent_line_keys.add(normalized)
                            newest_lines.append(content)
                            if len(newest_lines) >= recent_limit:
                                break
                        if len(newest_lines) >= recent_limit:
                            break
                    if len(newest_lines) >= recent_limit:
                        break

            # 4. Relevant recalled memories (use retriever directly
            #    with pre-fetched rapport/boosts to avoid re-fetching).
            results = self._retriever.recall(
                query=query,
                user_id=self.config.user_id,
                current_emotion=current_emotion,
                max_results=10,
                rapport_level=rapport_level,
                topic_boosts=topic_boosts,
            )
            if results:
                mem_lines = []
                for result in results:
                    content = safe_memory_content(result.memory)
                    unique_lines = []
                    for line in content.splitlines():
                        if is_ambient_line(line):
                            continue
                        line_key = context_line_key(line)
                        if (not line_key or line_key in recent_line_keys
                                or line_key in selected_memory_lines):
                            continue
                        selected_memory_lines.add(line_key)
                        unique_lines.append(line)
                    if unique_lines:
                        unique_content = "\n".join(unique_lines)
                        mem_lines.append(f"- {unique_content}")
                if mem_lines:
                    sections.append((
                        "Relevant memories",
                        "\n".join(mem_lines),
                        95,
                    ))

            # Broad profile data is useful, but never repeat a fact already
            # selected by query relevance or recent-conversation context.
            unique_profile_lines = [
                line for line in profile_lines
                if (not is_ambient_line(line)
                    and context_line_key(line) not in selected_memory_lines
                    and context_line_key(line) not in recent_line_keys)
            ]
            if unique_profile_lines:
                selected_memory_lines.update(
                    context_line_key(line) for line in unique_profile_lines
                )
                sections.append((
                    "Known facts about user",
                    "\n".join(unique_profile_lines),
                    90,
                ))

            # 5. Render the selected recent turns inside the same budget.
            if newest_lines:
                newest_lines.reverse()
                sections.append((
                    "Recent conversation (most recent last)",
                    "\n---\n".join(newest_lines),
                    96,
                ))

            # 6. People mentioned in current query
            people_context = self._extract_people_context(query)
            if people_context:
                sections.append(("People mentioned", people_context, 75))

            # 5. Emotional context — derive from pre-fetched mood_trend
            if (current_emotion and current_emotion.intensity() > 0.2
                    and "avg_valence" in mood_trend):
                v_diff = current_emotion.valence - mood_trend["avg_valence"]
                a_diff = current_emotion.arousal - mood_trend.get("avg_arousal", 0.0)
                magnitude = (v_diff ** 2 + a_diff ** 2) ** 0.5
                if magnitude > 0.25:
                    if abs(v_diff) > abs(a_diff):
                        detail = ("Current mood is notably more positive than usual"
                                  if v_diff > 0 else "Current mood is more negative than usual")
                    else:
                        detail = ("Current energy level is higher than usual"
                                  if a_diff > 0 else "Current energy level is lower than usual")
                    sections.append(("Emotional context", detail, 70))

            # 6. Mood trend (if notable) — reuse pre-fetched trend
            if mood_trend.get("trend") in ("improving", "declining", "volatile"):
                sections.append((
                    "Recent mood trend",
                    mood_trend.get("detail", ""),
                    60,
                ))

            # 7. Rapport guidance — reuse pre-fetched rapport
            if rapport_level != "new":
                sections.append((
                    "Relationship level",
                    f"{rapport.get('detail', '')}. {rapport.get('guidance', '')}",
                    55,
                ))

            # 8. Upcoming events and anniversaries (single calendar fetch)
            cal_mems = self._calendar._fetch_calendar_memories(
                user_id=self.config.user_id,
            )
            upcoming = self._calendar.get_upcoming_events(
                user_id=self.config.user_id, within_days=3,
                _prefetched=cal_mems,
            )
            anniversary = self._calendar.check_first_anniversary(
                user_id=self.config.user_id,
            )
            event_lines = []
            if anniversary:
                event_lines.append(
                    f"Milestone: {anniversary['milestone']} since first interaction"
                )
            for event in upcoming[:3]:
                if event["is_today"]:
                    event_lines.append(f"TODAY: {event['description']}")
                else:
                    event_lines.append(
                        f"In {event['days_until']} days: {event['description']}"
                    )
            today_activities = self._calendar.is_recurring_day(
                user_id=self.config.user_id, _prefetched=cal_mems,
            )
            for act in today_activities:
                event_lines.append(f"Today's recurring: {act}")
            if event_lines:
                sections.append((
                    "Calendar awareness",
                    "\n".join(event_lines),
                    65,
                ))

            # 9. Proactive suggestions — pass pre-fetched mood_trend
            if include_proactive:
                suggestions = self._proactive.suggest(
                    current_content=query,
                    user_id=self.config.user_id,
                    limit=2,
                    current_emotion=current_emotion,
                    mood_trend=mood_trend.get("trend"),
                )
                if suggestions:
                    selected_keys = selected_memory_lines | recent_line_keys
                    sug_lines = []
                    for suggestion in suggestions:
                        memory = suggestion.get("memory")
                        if memory and memory_has_ambient(memory):
                            continue
                        formatted = self._proactive.format_suggestion(suggestion)
                        suggestion_key = context_line_key(formatted)
                        overlaps_selected = any(
                            min(len(memory_key), len(suggestion_key)) >= 16
                            and (memory_key in suggestion_key
                                 or suggestion_key in memory_key)
                            for memory_key in selected_keys
                        )
                        if not overlaps_selected:
                            sug_lines.append(formatted)
                    if sug_lines:
                        sections.append((
                            "You could mention",
                            "\n".join(sug_lines),
                            50,
                        ))

            # Compile sections within token budget (priority order). Apply one
            # final output-boundary dedup pass so calendar, people, identity,
            # mood, profile, recent, and retrieval cannot repeat each other.
            sections.sort(key=lambda s: s[2], reverse=True)
            parts = ["[Memory context:]"]
            total_chars = len(parts[0])
            rendered_line_keys: set[str] = set()

            for label, content, _priority in sections:
                unique_lines: list[str] = []
                for line in content.splitlines():
                    stripped = line.strip()
                    if not stripped:
                        continue
                    if stripped == "---":
                        unique_lines.append(stripped)
                        continue
                    if is_ambient_line(stripped):
                        continue
                    line_key = context_line_key(stripped)
                    overlaps_rendered = any(
                        min(len(line_key), len(rendered_key)) >= 16
                        and (line_key in rendered_key or rendered_key in line_key)
                        for rendered_key in rendered_line_keys
                    )
                    if not line_key or line_key in rendered_line_keys or overlaps_rendered:
                        continue
                    rendered_line_keys.add(line_key)
                    unique_lines.append(line)
                if not unique_lines:
                    continue
                section_text = f"\n[{label}:]\n" + "\n".join(unique_lines)
                if total_chars + len(section_text) > max_chars:
                    header = f"\n[{label}:]\n"
                    remaining = max_chars - total_chars - len(header)
                    if remaining > 50:
                        if label == "Recent conversation (most recent last)":
                            separator = "\n---\n"
                            omitted = "...\n---\n"
                            available = remaining - len(omitted)
                            kept: list[str] = []
                            used = 0
                            for chunk in reversed(content.split(separator)):
                                cost = len(chunk) + (len(separator) if kept else 0)
                                if used + cost > available:
                                    break
                                kept.append(chunk)
                                used += cost
                            if kept:
                                trimmed = omitted + separator.join(reversed(kept))
                            else:
                                trimmed = f"{content[:remaining - 3]}..."
                            parts.append(f"{header}{trimmed}")
                        else:
                            parts.append(f"{header}{content[:remaining - 3]}...")
                        total_chars = max_chars
                    continue
                parts.append(section_text)
                total_chars += len(section_text)

            context = "".join(parts)

        self._perf.record("build_context", t["elapsed_ms"])
        return context

    def _extract_people_context(self, text: str) -> str:
        """Check if any known people are mentioned in text and return their info.

        Uses a cached name set and pre-compiled regex patterns to avoid
        repeated compilation. Cache is populated on first call per session
        and cleared on session boundaries.

        When NER is available, also checks for PERSON entities that match
        known people — catches references the regex might miss (e.g.
        full names, nicknames the model recognises).
        """
        if self._people_cache is None:
            self._people_cache = self.get_all_people()
            self._people_patterns: list[tuple[re.Pattern, dict]] = []
            for person in self._people_cache:
                name = person.get("name", "")
                if name:
                    pat = re.compile(r'\b' + re.escape(name.lower()) + r'\b')
                    self._people_patterns.append((pat, person))

        if not self._people_patterns:
            return ""

        mentioned_names: set[str] = set()
        mentioned: list[str] = []
        text_lower = text.lower()

        # Regex-based matching (always runs)
        for pat, person in self._people_patterns:
            if pat.search(text_lower):
                name = person.get("name", "")
                mentioned_names.add(name.lower())
                rel = person.get("relationship", "")
                facts = person.get("facts", [])
                info = f"- {name} (user's {rel})"
                if facts:
                    info += f": {facts[0][:80]}"
                mentioned.append(info)

        # NER-based matching (supplements regex when available)
        if self._ner is not None:
            ner_people = self._ner.extract_people(text)
            for ner_name in ner_people:
                if ner_name.lower() in mentioned_names:
                    continue
                for person in self._people_cache:
                    known_name = person.get("name", "")
                    if known_name and known_name.lower() in ner_name.lower():
                        mentioned_names.add(known_name.lower())
                        rel = person.get("relationship", "")
                        facts = person.get("facts", [])
                        info = f"- {known_name} (user's {rel})"
                        if facts:
                            info += f": {facts[0][:80]}"
                        mentioned.append(info)
                        break

        return "\n".join(mentioned)

    # ========== Tag Search ==========

    def search_by_tags(
        self, tags: list[str], limit: int = 50,
    ) -> list[Memory]:
        """Search memories that contain all specified tags."""
        try:
            search_by_tags = getattr(self._storage, "search_by_tags")
            memories = search_by_tags(
                tags, user_id=self.config.user_id, limit=limit,
            )
        except AttributeError:
            all_mems = self._storage.get_recent_memories(
                user_id=self.config.user_id, limit=limit * 5,
            )
            tag_set = set(tags)
            memories = [m for m in all_mems if tag_set <= m.tags]
        return [
            memory for memory in memories
            if not is_ambient_memory(memory)
        ][:limit]

    # ========== Maintenance ==========

    def consolidate(self) -> dict[str, int]:
        """Manually trigger memory consolidation.

        Consolidates episodic memories into semantic knowledge,
        then runs archival maintenance to keep the active memory
        set from growing unbounded.
        """
        with timer("consolidate") as t:
            stats = self._consolidator.consolidate(user_id=self.config.user_id)

            # After consolidation, archive old weak memories that have
            # already contributed their knowledge to semantic facts.
            sc = self.config.scale
            archived = self._storage.archive_weak_memories(
                user_id=self.config.user_id,
                max_strength=sc.archive_strength_threshold,
                min_age_days=sc.archive_after_days,
                consolidated_only=sc.archive_consolidated_only,
                limit=sc.archive_batch_size,
            )
            stats["memories_archived"] = archived

            # Enforce hard budget cap
            budget_archived = self._storage.enforce_memory_budget(
                user_id=self.config.user_id,
                max_memories=sc.max_memories_per_user,
            )
            stats["budget_archived"] = budget_archived

        self._perf.record("consolidate", t["elapsed_ms"])
        return stats

    def get_stats(self) -> dict[str, Any]:
        """Get memory system statistics."""
        counts = self._storage.count_memories(user_id=self.config.user_id)
        return {
            "memory_counts": counts,
            "total_memories": sum(counts.values()),
            "current_session": self._current_session,
            "sensory_buffer_size": self._sensory.buffer_size,
            "performance": {
                op: self._perf.stats(op)
                for op in [
                    "store_message", "store_fact", "recall",
                    "recall_context", "build_context", "consolidate",
                ]
            },
        }

    def get_growth_stats(self) -> dict[str, Any]:
        """Get detailed growth statistics for capacity monitoring.

        Returns active/archived counts, association count, keyword index
        size, time range, and average strength. Use this to monitor how
        fast a user's data is growing and whether archival is keeping up.
        """
        return self._storage.get_growth_stats(user_id=self.config.user_id)

    def export_user_data(self) -> dict[str, Any]:
        """Export all data for the current user (GDPR data portability).

        Returns a dict with memories categorized by type, associations,
        identity traits, relationships, and profile data.
        """
        user_id = self.config.user_id

        regular_memories = []
        mood_snapshots = []
        calendar_events = []

        for mem_type in MemoryType:
            mems = self._storage.get_memories_by_type(
                mem_type, user_id=user_id, limit=100_000, include_archived=True,
            )
            for mem in mems:
                d = mem.to_dict()
                d.pop("embedding", None)
                if "__mood_snapshot__" in mem.tags:
                    mood_snapshots.append(d)
                elif "__calendar_event__" in mem.tags:
                    calendar_events.append(d)
                else:
                    regular_memories.append(d)

        all_assocs = self._storage.get_all_associations_for_user(user_id)

        return {
            "user_id": user_id,
            "exported_at": time.time(),
            "memories": regular_memories,
            "mood_history": mood_snapshots,
            "calendar_events": calendar_events,
            "associations": [a.to_dict() for a in all_assocs],
            "identity_traits": self.get_all_identity_traits(),
            "relationships": self.get_all_people(),
            "profile": self.get_user_profile(),
        }

    def re_embed_all(self) -> dict[str, int]:
        """Re-embed all memories using the current embedder.

        Call this after switching to a new embedder so existing memories
        become searchable with the new embedding space. Without this,
        old embeddings are incompatible and vector search returns garbage.

        Returns stats: {total, re_embedded, skipped, errors, error_details}.
        """
        logger = logging.getLogger(__name__)

        stats: dict[str, Any] = {
            "total": 0, "re_embedded": 0, "skipped": 0,
            "errors": 0, "error_details": [],
        }

        batch_size = 100
        has_batch_embed = hasattr(self._embedder, "embed_batch")

        for mem_type in MemoryType:
            memories = self._storage.get_memories_by_type(
                mem_type, user_id=self.config.user_id,
                limit=100_000, include_archived=True,
            )
            pending: list[Memory] = []
            pending_texts: list[str] = []
            for mem in memories:
                stats["total"] += 1
                text = mem.content
                if not text or not text.strip():
                    stats["skipped"] += 1
                    continue
                pending.append(mem)
                pending_texts.append(text)

                if len(pending) >= batch_size:
                    self._re_embed_batch(
                        pending, pending_texts, has_batch_embed,
                        stats, logger,
                    )
                    pending.clear()
                    pending_texts.clear()

            if pending:
                self._re_embed_batch(
                    pending, pending_texts, has_batch_embed,
                    stats, logger,
                )

        # Every embedding vector just changed — the IVF index's centroids and
        # cell assignments are now stale and would probe the wrong cells.
        # Invalidate so the next vector search rebuilds from the new vectors.
        if hasattr(self._storage, "invalidate_vector_index"):
            self._storage.invalidate_vector_index()

        self._storage.save_embedder_state(self._embedder.get_idf_state())
        if hasattr(self._storage, "save_component_state"):
            self._storage.save_component_state(
                self._EMBEDDER_META_KEY,
                {"type": self._infer_embedder_type(),
                 "dimensions": self._embedder.dimensions},
            )
        return stats

    def performance_report(self) -> str:
        """Get a human-readable performance report."""
        return self._perf.report()

    def close(self) -> None:
        """Close the engine and release resources."""
        try:
            if self._current_session:
                self.end_session()
            self._storage.save_embedder_state(self._embedder.get_idf_state())
        finally:
            self._storage.close()

    # ========== Internal ==========

    _EMBEDDER_META_KEY = "embedder_meta"

    def _check_embedder_migration(self) -> None:
        """Detect embedder type/dimension changes and handle migration.

        Stores {"type": ..., "dimensions": ...} via save_component_state
        on first run. On subsequent runs, compares stored metadata with
        the current embedder. If they differ and the DB has memories:

        - auto_migrate=False (default): logs a warning with instructions.
        - auto_migrate=True: runs re_embed_all() automatically.

        Safe to call before _init_layers() — only touches _storage and
        _embedder, which are already initialized.
        """
        logger = logging.getLogger(__name__)

        current_type = self._infer_embedder_type()
        current_dims = self._embedder.dimensions
        current_meta = {"type": current_type, "dimensions": current_dims}

        if not hasattr(self._storage, "load_component_state"):
            return

        stored = self._storage.load_component_state(self._EMBEDDER_META_KEY)

        if stored is None:
            # First run (or pre-migration DB). Stamp current metadata.
            if hasattr(self._storage, "save_component_state"):
                self._storage.save_component_state(
                    self._EMBEDDER_META_KEY, current_meta,
                )
            return

        stored_type = stored.get("type", "unknown")
        stored_dims = stored.get("dimensions", 0)

        if stored_type == current_type and stored_dims == current_dims:
            return

        # Mismatch detected. Check if DB actually has memories to migrate.
        mem_count = 0
        if hasattr(self._storage, "count_total"):
            mem_count = self._storage.count_total(
                user_id=self.config.user_id, include_archived=True,
            )

        if mem_count == 0:
            # Empty DB — just update metadata, no migration needed.
            self._storage.save_component_state(
                self._EMBEDDER_META_KEY, current_meta,
            )
            return

        if self.config.embedding.auto_migrate:
            logger.info(
                "Embedder changed (%s/%dd -> %s/%dd) with %d memories. "
                "auto_migrate=True: running re_embed_all()...",
                stored_type, stored_dims, current_type, current_dims,
                mem_count,
            )
            stats = self.re_embed_all()
            self._storage.save_component_state(
                self._EMBEDDER_META_KEY, current_meta,
            )
            logger.info(
                "Migration complete: %d re-embedded, %d skipped, %d errors.",
                stats["re_embedded"], stats["skipped"], stats["errors"],
            )
        else:
            logger.warning(
                "Embedder mismatch: DB has %d memories embedded with "
                "%s (%dd) but current embedder is %s (%dd). "
                "Similarity scores will be unreliable. Fix: call "
                "engine.re_embed_all(), or set "
                "EmbeddingConfig(auto_migrate=True) to migrate "
                "automatically on startup.",
                mem_count, stored_type, stored_dims,
                current_type, current_dims,
            )

    def _infer_embedder_type(self) -> str:
        """Determine a stable type string for the current embedder."""
        cls_name = type(self._embedder).__name__
        if cls_name == "TransformerEmbedder":
            return "transformer"
        if cls_name == "BuiltinEmbedder":
            return "builtin"
        return cls_name

    @staticmethod
    def _create_emotion_detector(config: CortexConfig):
        """Create an emotion detector from config, or None if disabled."""
        if not config.emotion.auto_detect:
            return None
        if config.emotion.detector_type == "transformer":
            try:
                from .nlp.emotion import TransformerEmotionDetector
                return TransformerEmotionDetector(
                    model_name=config.emotion.transformer_model,
                    device=config.emotion.transformer_device,
                )
            except (ImportError, OSError):
                pass
        from .nlp.emotion import BuiltinEmotionDetector
        return BuiltinEmotionDetector()

    @staticmethod
    def _create_ner(config: CortexConfig):
        """Create a SpacyNER instance if configured and available."""
        if not config.ner.enabled:
            return None
        try:
            from .nlp.ner import SpacyNER
            return SpacyNER(model_name=config.ner.spacy_model)
        except (ImportError, OSError):
            return None

    @staticmethod
    def _create_embedder(config: CortexConfig) -> Embedder:
        """Create an embedder from config settings."""
        if config.embedding.embedder_type == "transformer":
            from .embedding.transformer import TransformerEmbedder
            return TransformerEmbedder(
                model_name=config.embedding.transformer_model,
                device=config.embedding.transformer_device,
            )
        return BuiltinEmbedder(
            dimensions=config.embedding.dimensions,
            num_hash_features=config.embedding.num_hash_features,
            ngram_range=config.embedding.ngram_range,
            use_bigrams=config.embedding.use_word_bigrams,
            seed=config.embedding.hash_seed,
        )

    def _re_embed_batch(
        self,
        mems: list[Memory],
        texts: list[str],
        has_batch_embed: bool,
        stats: dict[str, Any],
        logger: logging.Logger,
    ) -> None:
        """Re-embed a batch of memories and persist them."""
        try:
            if has_batch_embed:
                embeddings = self._embedder.embed_batch(texts)
                for mem, text, emb in zip(mems, texts, embeddings):
                    mem.embedding = emb
                    self._embedder.update_idf(text)
                    stats["re_embedded"] += 1
            else:
                for mem, text in zip(mems, texts):
                    mem.embedding = self._embedder.embed(text)
                    self._embedder.update_idf(text)
                    stats["re_embedded"] += 1
            self._storage.update_memories_batch(mems)
        except Exception as exc:
            for mem, text in zip(mems, texts):
                try:
                    mem.embedding = self._embedder.embed(text)
                    self._embedder.update_idf(text)
                    self._storage.update_memories_batch([mem])
                    stats["re_embedded"] += 1
                except Exception as inner_exc:
                    stats["errors"] += 1
                    detail = f"{mem.id}: {type(inner_exc).__name__}: {inner_exc}"
                    if len(stats["error_details"]) < 50:
                        stats["error_details"].append(detail)
                    logger.warning(
                        "re_embed_all failed on memory %s: %s", mem.id, inner_exc,
                    )

    def _auto_associate(self, memory: Memory) -> None:
        """Automatically create associations for a new memory.

        Uses a session-scoped ring buffer instead of querying the DB
        each time. The ring is seeded from DB at start_session() and
        updated as new memories are stored.
        """
        self._graph.auto_associate(
            new_memory=memory,
            recent_memories=list(self._recent_memories_ring),
            embedder=self._embedder,
        )
        self._recent_memories_ring.append(memory)

    # ========== Context Manager ==========

    def __enter__(self) -> CortexEngine:
        return self

    def __exit__(self, *args) -> None:
        self.close()
