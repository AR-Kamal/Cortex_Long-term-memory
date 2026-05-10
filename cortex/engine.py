"""
CortexEngine — The Orchestrator

This is the main entry point for the Cortex memory system.
It wires together all the layers, manages the lifecycle,
and provides a clean API for the AI companion to use.

Think of it as the "thalamus" — routing information between
all the specialized brain regions.
"""

from __future__ import annotations

import time
import uuid
from functools import cached_property
from pathlib import Path
from typing import Optional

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
from .utils.text import extract_keywords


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
    ) -> None:
        self.config = config or CortexConfig()
        self._perf = PerformanceTracker()

        # Initialize storage — use injected backend or create default SQLite
        if storage is not None:
            self._storage = storage
        else:
            db_path = self.config.resolve_db_path()
            self._storage = SQLiteBackend(
                db_path=db_path,
                wal_mode=self.config.storage.wal_mode,
                max_cache_embeddings=self.config.storage.max_cache_embeddings,
            )

        # Initialize embedding — use injected embedder or create default
        if embedder is not None:
            self._embedder = embedder
        else:
            self._embedder = BuiltinEmbedder(
                dimensions=self.config.embedding.dimensions,
                num_hash_features=self.config.embedding.num_hash_features,
                ngram_range=self.config.embedding.ngram_range,
                use_bigrams=self.config.embedding.use_word_bigrams,
                seed=self.config.embedding.hash_seed,
            )

        # Restore IDF state from previous runs (prevents embedding drift)
        idf_state = self._storage.load_embedder_state()
        if idf_state:
            self._embedder.set_idf_state(idf_state)

        self._init_layers()

    def _init_layers(self) -> None:
        """Initialize all memory layers, graph, consolidation, and retrieval.

        Shared by __init__ and _from_backend to avoid duplication.
        Assumes self.config, self._storage, self._embedder, and self._perf
        are already set.
        """
        config = self.config

        # Memory layers
        self._sensory = SensoryBuffer(
            max_size=config.sensory.max_buffer_size,
            summary_threshold=config.sensory.summary_threshold,
        )
        self._episodic = EpisodicLayer(self._storage, self._embedder)
        self._semantic = SemanticLayer(self._storage, self._embedder)
        self._emotional = EmotionalLayer(self._storage)
        self._identity = IdentityLayer(self._storage, self._embedder)
        self._relationships = RelationshipTracker(self._storage, self._embedder)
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

        # Association graph
        self._graph = AssociationGraph(
            storage=self._storage,
            max_associations_per_memory=config.graph.max_associations_per_memory,
            auto_associate_threshold=config.graph.auto_associate_threshold,
            temporal_window_seconds=config.graph.temporal_window_seconds,
        )

        # Consolidation (with feedback loop to identity/relationships)
        self._consolidator = MemoryConsolidator(
            storage=self._storage,
            embedder=self._embedder,
            semantic_layer=self._semantic,
            similarity_threshold=config.consolidation.similarity_threshold,
            min_cluster_size=config.consolidation.min_episodes_to_consolidate,
            max_cluster_size=config.consolidation.max_cluster_size,
            relationship_tracker=self._relationships,
            identity_layer=self._identity,
        )

        # Retrieval
        self._retriever = RippleRetriever(
            storage=self._storage,
            embedder=self._embedder,
            episodic=self._episodic,
            semantic=self._semantic,
            emotional=self._emotional,
            graph=self._graph,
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
    ) -> CortexEngine:
        """Create an engine using a pre-existing storage backend.

        Used by CortexManager for per-user sharding — the ShardManager
        provides the backend, so we skip creating a new one.
        """
        engine = object.__new__(cls)
        engine.config = config
        engine._perf = PerformanceTracker()
        engine._storage = storage

        # Initialize embedding — use injected embedder or create default
        if embedder is not None:
            engine._embedder = embedder
        else:
            engine._embedder = BuiltinEmbedder(
                dimensions=config.embedding.dimensions,
                num_hash_features=config.embedding.num_hash_features,
                ngram_range=config.embedding.ngram_range,
                use_bigrams=config.embedding.use_word_bigrams,
                seed=config.embedding.hash_seed,
            )
        idf_state = storage.load_embedder_state()
        if idf_state:
            engine._embedder.set_idf_state(idf_state)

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
        return sid

    def end_session(self) -> list[Memory]:
        """End the current session and flush the sensory buffer to long-term memory."""
        # Capture buffered turns before flushing (for emotional marker creation)
        buffered_turns = list(self._sensory._buffer)

        memories = self._sensory.flush_all()
        stored = []
        for mem in memories:
            mem.user_id = self.config.user_id
            self._context_ns.tag_memory(mem)
            mem = self._episodic.store(mem)
            self._auto_associate(mem)
            stored.append(mem)

        # Create emotional markers for emotionally significant turns
        # that weren't captured during real-time processing
        for turn in buffered_turns:
            if turn.emotion.intensity() > 0.3:
                self._emotional.store_emotional_marker(
                    content=turn.content,
                    emotion=turn.emotion,
                    user_id=self.config.user_id,
                    session_id=turn.session_id,
                )

        # Record mood snapshot for cross-session trend tracking
        if buffered_turns:
            self._mood_tracker.record_session_mood(
                session_id=self._current_session,
                turns_content=[t.content for t in buffered_turns],
                emotions=[t.emotion for t in buffered_turns],
                user_id=self.config.user_id,
            )

        # Auto-consolidate if enough time has passed
        if self.config.consolidation.auto_consolidate:
            if self._consolidator.should_consolidate(
                self.config.consolidation.consolidation_interval_hours
            ):
                self._consolidator.consolidate(user_id=self.config.user_id)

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
            turn = ConversationTurn(
                role=role,
                content=content,
                session_id=self._current_session,
                emotion=emotion or EmotionalState(),
                metadata=metadata or {},
            )

            # Auto-extract relationships and dates from user messages
            if role == "user":
                self._relationships.extract_and_store(
                    content, user_id=self.config.user_id,
                )
                self._calendar.extract_and_store_dates(
                    content, user_id=self.config.user_id,
                )

            # Add to sensory buffer — it decides if this needs immediate encoding
            immediate_memory = self._sensory.add_turn(turn)

            if immediate_memory:
                immediate_memory.user_id = self.config.user_id
                # Tag with active context namespace
                self._context_ns.tag_memory(immediate_memory)
                immediate_memory = self._episodic.store(immediate_memory)
                self._auto_associate(immediate_memory)

                # Store emotional marker if emotionally significant
                if emotion and emotion.intensity() > 0.3:
                    self._emotional.store_emotional_marker(
                        content=content,
                        emotion=emotion,
                        user_id=self.config.user_id,
                        session_id=self._current_session,
                    )

        self._perf.record("store_message", t["elapsed_ms"])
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
        return results

    def recall_context(
        self,
        query: str,
        current_emotion: EmotionalState | None = None,
        max_tokens: int = 2000,
    ) -> str:
        """Recall memories formatted as context text for an LLM prompt.

        Convenience method that returns a formatted string ready to be
        injected into a conversation prompt.
        """
        with timer("recall_context", warn_ms=2000) as t:
            context = self._retriever.recall_for_context(
                query=query,
                user_id=self.config.user_id,
                current_emotion=current_emotion,
                max_tokens=max_tokens,
            )

        self._perf.record("recall_context", t["elapsed_ms"])
        return context

    # ========== Temporal Retrieval ==========

    def recall_time_window(
        self,
        start_time: float | None = None,
        end_time: float | None = None,
        limit: int = 20,
    ) -> list[Memory]:
        """Recall memories from a specific time window.

        For "what did we talk about last week?" type queries.
        """
        return self._storage.search_by_time_window(
            user_id=self.config.user_id,
            start_time=start_time,
            end_time=end_time,
            limit=limit,
        )

    def recall_session(self, session_id: str) -> list[Memory]:
        """Recall all memories from a specific conversation session."""
        return self._storage.get_memories_by_session(
            session_id=session_id, user_id=self.config.user_id,
        )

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
        """
        return self._proactive.suggest_for_returning_user(
            user_id=self.config.user_id,
            limit=limit,
            min_absence_hours=min_absence_hours,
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
    ) -> str:
        """Build a comprehensive memory context for LLM prompting.

        Unlike recall_context() which just returns matching memories,
        this compiles ALL relevant memory types into one coherent context:
        - AI identity traits (who am I?)
        - User profile facts (who is the user?)
        - Relationship info for mentioned people
        - Relevant episodic memories (what happened before?)
        - Emotional context (how is the user feeling?)
        - Mood trend (how have they been feeling lately?)
        - Proactive suggestions (what could I bring up?)

        Prioritized and trimmed to fit within the token budget.
        """
        with timer("build_context", warn_ms=3000) as t:
            sections: list[tuple[str, str, int]] = []  # (label, content, priority)

            # 1. AI Identity (highest priority — always include)
            identity = self.get_identity_context()
            if identity:
                sections.append(("Identity", identity, 100))

            # 2. User profile facts
            profile = self.get_user_profile()
            if profile:
                profile_lines = []
                for category, facts in profile.items():
                    for fact in facts[:5]:
                        profile_lines.append(f"- {fact}")
                if profile_lines:
                    sections.append((
                        "Known facts about user",
                        "\n".join(profile_lines),
                        90,
                    ))

            # 3. Relevant recalled memories
            results = self.recall(
                query=query, current_emotion=current_emotion, max_results=10,
            )
            if results:
                mem_lines = []
                for r in results:
                    content = r.memory.summary or r.memory.content[:150]
                    mem_lines.append(f"- {content}")
                sections.append((
                    "Relevant memories",
                    "\n".join(mem_lines),
                    80,
                ))

            # 4. People mentioned in current query
            people_context = self._extract_people_context(query)
            if people_context:
                sections.append(("People mentioned", people_context, 75))

            # 5. Emotional context
            if current_emotion and current_emotion.intensity() > 0.2:
                mood_comparison = self.compare_mood_to_baseline(current_emotion)
                if mood_comparison.get("differs"):
                    sections.append((
                        "Emotional context",
                        mood_comparison.get("detail", ""),
                        70,
                    ))

            # 6. Mood trend (if notable)
            trend = self.get_mood_trend(days=14)
            if trend.get("trend") in ("improving", "declining", "volatile"):
                sections.append((
                    "Recent mood trend",
                    trend.get("detail", ""),
                    60,
                ))

            # 7. Rapport guidance (helps AI calibrate tone)
            rapport = self._rapport.assess_rapport(user_id=self.config.user_id)
            if rapport.get("level") != "new":
                sections.append((
                    "Relationship level",
                    f"{rapport.get('detail', '')}. {rapport.get('guidance', '')}",
                    55,
                ))

            # 8. Upcoming events and anniversaries
            upcoming = self.get_upcoming_events(within_days=3)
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
                user_id=self.config.user_id,
            )
            for act in today_activities:
                event_lines.append(f"Today's recurring: {act}")
            if event_lines:
                sections.append((
                    "Calendar awareness",
                    "\n".join(event_lines),
                    65,
                ))

            # 9. Proactive suggestions (lowest priority but high value)
            if include_proactive:
                suggestions = self.suggest_memories(
                    current_content=query,
                    current_emotion=current_emotion,
                    limit=2,
                )
                if suggestions:
                    sug_lines = [
                        self._proactive.format_suggestion(s)
                        for s in suggestions
                    ]
                    sections.append((
                        "You could mention",
                        "\n".join(sug_lines),
                        50,
                    ))

            # Compile sections within token budget (priority order)
            sections.sort(key=lambda s: s[2], reverse=True)
            max_chars = max_tokens * 4  # ~4 chars per token

            parts = ["[Memory context:]"]
            total_chars = len(parts[0])

            for label, content, _priority in sections:
                section_text = f"\n[{label}:]\n{content}"
                if total_chars + len(section_text) > max_chars:
                    # Try truncating this section to fit remaining space
                    remaining = max_chars - total_chars - len(f"\n[{label}:]\n")
                    if remaining > 50:
                        parts.append(f"\n[{label}:]\n{content[:remaining]}...")
                    break
                parts.append(section_text)
                total_chars += len(section_text)

            context = "\n".join(parts)

        self._perf.record("build_context", t["elapsed_ms"])
        return context

    def _extract_people_context(self, text: str) -> str:
        """Check if any known people are mentioned in text and return their info."""
        all_people = self.get_all_people()
        if not all_people:
            return ""

        mentioned = []
        text_lower = text.lower()
        for person in all_people:
            name = person.get("name", "")
            if name and name.lower() in text_lower:
                rel = person.get("relationship", "")
                facts = person.get("facts", [])
                info = f"- {name} (user's {rel})"
                if facts:
                    info += f": {facts[0][:80]}"
                mentioned.append(info)

        return "\n".join(mentioned)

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

    def get_stats(self) -> dict[str, any]:
        """Get memory system statistics."""
        counts = self._storage.count_memories(user_id=self.config.user_id)
        return {
            "memory_counts": counts,
            "total_memories": sum(counts.values()),
            "current_session": self._current_session,
            "sensory_buffer_size": len(self._sensory._buffer),
            "performance": {
                op: self._perf.stats(op)
                for op in ["store_message", "recall", "recall_context", "consolidate"]
            },
        }

    def get_growth_stats(self) -> dict[str, any]:
        """Get detailed growth statistics for capacity monitoring.

        Returns active/archived counts, association count, keyword index
        size, time range, and average strength. Use this to monitor how
        fast a user's data is growing and whether archival is keeping up.
        """
        return self._storage.get_growth_stats(user_id=self.config.user_id)

    def re_embed_all(self) -> dict[str, int]:
        """Re-embed all memories using the current embedder.

        Call this after switching to a new embedder so existing memories
        become searchable with the new embedding space. Without this,
        old embeddings are incompatible and vector search returns garbage.

        Returns stats: {total, re_embedded, skipped, errors}.
        """
        stats = {"total": 0, "re_embedded": 0, "skipped": 0, "errors": 0}

        for mem_type in MemoryType:
            memories = self._storage.get_memories_by_type(
                mem_type, user_id=self.config.user_id,
                limit=100_000, include_archived=True,
            )
            for mem in memories:
                stats["total"] += 1
                text = mem.content
                if not text or not text.strip():
                    stats["skipped"] += 1
                    continue
                try:
                    mem.embedding = self._embedder.embed(text)
                    self._embedder.update_idf(text)
                    self._storage.update_memory(mem)
                    stats["re_embedded"] += 1
                except Exception:
                    stats["errors"] += 1

        # Persist new IDF state
        self._storage.save_embedder_state(self._embedder.get_idf_state())
        return stats

    def performance_report(self) -> str:
        """Get a human-readable performance report."""
        return self._perf.report()

    def close(self) -> None:
        """Close the engine and release resources."""
        if self._current_session:
            self.end_session()
        # Persist IDF state so embeddings stay consistent across restarts
        self._storage.save_embedder_state(self._embedder.get_idf_state())
        self._storage.close()

    # ========== Internal ==========

    def _auto_associate(self, memory: Memory) -> None:
        """Automatically create associations for a new memory."""
        recent = self._storage.get_recent_memories(
            user_id=self.config.user_id, limit=30
        )
        self._graph.auto_associate(
            new_memory=memory,
            recent_memories=recent,
            embedder=self._embedder,
        )

    # ========== Context Manager ==========

    def __enter__(self) -> CortexEngine:
        return self

    def __exit__(self, *args) -> None:
        self.close()
