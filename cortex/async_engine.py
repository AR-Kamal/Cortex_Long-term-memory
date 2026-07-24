"""
AsyncCortexEngine — Non-blocking wrapper for async frameworks

When Cortex runs inside an async application (FastAPI, Discord bots,
aiohttp servers, etc.), the sync CortexEngine blocks the event loop
during embedding, storage I/O, and graph traversal.

AsyncCortexEngine solves this by delegating every blocking call to
a thread pool via asyncio.to_thread(). The underlying CortexEngine
is unchanged — this is a thin async adapter, not a rewrite.

Usage:
    from cortex import AsyncCortexEngine, CortexConfig

    async with AsyncCortexEngine(CortexConfig(user_id="alex")) as engine:
        await engine.store_message("user", "My dog Max loves fetch!")
        results = await engine.recall("tell me about my pets")

All public methods from CortexEngine are available as async versions.
Lightweight in-memory methods (set_context, get_context, set_privacy_mode)
remain synchronous since they don't block.
"""

from __future__ import annotations

import asyncio
from functools import cached_property
from typing import Any

from .config import CortexConfig
from .engine import CortexEngine
from .protocols import Embedder, StorageBackend
from .types import EmotionalState, EmotionalTone, Memory, MemoryType, RetrievalResult


# ========== Async Sub-API Wrappers ==========
# Each wraps the sync sub-API's methods in asyncio.to_thread() so
# they never block the event loop.


class _AsyncIdentityAPI:
    __slots__ = ("_sync",)

    def __init__(self, sync_api) -> None:
        self._sync = sync_api

    async def set_trait(
        self, trait_name: str, trait_value: str, category: str = "personality",
    ) -> Memory:
        return await asyncio.to_thread(
            self._sync.set_trait, trait_name, trait_value, category,
        )

    async def get_trait(self, trait_name: str) -> str | None:
        return await asyncio.to_thread(self._sync.get_trait, trait_name)

    async def get_all_traits(self) -> dict[str, str]:
        return await asyncio.to_thread(self._sync.get_all_traits)

    async def get_context(self) -> str:
        return await asyncio.to_thread(self._sync.get_context)


class _AsyncPeopleAPI:
    __slots__ = ("_sync",)

    def __init__(self, sync_api) -> None:
        self._sync = sync_api

    async def get(self, name: str) -> dict | None:
        return await asyncio.to_thread(self._sync.get, name)

    async def get_all(self) -> list[dict]:
        return await asyncio.to_thread(self._sync.get_all)

    async def get_family(self) -> list[dict]:
        return await asyncio.to_thread(self._sync.get_family)

    async def get_stale(self, days: float = 90) -> list[dict]:
        return await asyncio.to_thread(self._sync.get_stale, days)

    async def get_emotional_triggers(self, tone: EmotionalTone) -> list[str]:
        return await asyncio.to_thread(self._sync.get_emotional_triggers, tone)


class _AsyncMoodAPI:
    __slots__ = ("_sync",)

    def __init__(self, sync_api) -> None:
        self._sync = sync_api

    async def get_trend(self, days: int = 30) -> dict:
        return await asyncio.to_thread(self._sync.get_trend, days)

    async def compare_to_baseline(self, current_emotion: EmotionalState) -> dict:
        return await asyncio.to_thread(
            self._sync.compare_to_baseline, current_emotion,
        )

    async def get_topic_correlations(self) -> list[dict]:
        return await asyncio.to_thread(self._sync.get_topic_correlations)

    async def get_emotional_profile(self) -> dict[str, float]:
        return await asyncio.to_thread(self._sync.get_emotional_profile)


class _AsyncHabitsAPI:
    __slots__ = ("_sync",)

    def __init__(self, sync_api) -> None:
        self._sync = sync_api

    async def analyze(self) -> dict:
        return await asyncio.to_thread(self._sync.analyze)

    async def is_unusual_time(self) -> dict:
        return await asyncio.to_thread(self._sync.is_unusual_time)

    async def detect_frequency_change(self, recent_days: int = 14) -> dict:
        return await asyncio.to_thread(
            self._sync.detect_frequency_change, recent_days,
        )

    async def get_topic_schedule(self) -> list[dict]:
        return await asyncio.to_thread(self._sync.get_topic_schedule)


class _AsyncCalendarAPI:
    __slots__ = ("_sync",)

    def __init__(self, sync_api) -> None:
        self._sync = sync_api

    async def get_upcoming_events(self, within_days: int = 7) -> list[dict]:
        return await asyncio.to_thread(
            self._sync.get_upcoming_events, within_days,
        )

    async def store_event(
        self, title: str, month: int, day: int,
        recurring: bool = True, event_type: str = "custom",
    ) -> Memory | None:
        return await asyncio.to_thread(
            self._sync.store_event, title, month, day, recurring, event_type,
        )

    async def check_anniversary(self) -> dict | None:
        return await asyncio.to_thread(self._sync.check_anniversary)

    async def get_todays_activities(self) -> list[str]:
        return await asyncio.to_thread(self._sync.get_todays_activities)


class _AsyncForgettingAPI:
    __slots__ = ("_sync",)

    def __init__(self, sync_api) -> None:
        self._sync = sync_api

    async def forget_topic(self, topic: str, mode: str = "suppress") -> dict:
        return await asyncio.to_thread(self._sync.forget_topic, topic, mode)

    async def forget_person(self, person_name: str, mode: str = "suppress") -> dict:
        return await asyncio.to_thread(
            self._sync.forget_person, person_name, mode,
        )

    async def forget_time_range(
        self, start_time: float, end_time: float, mode: str = "suppress",
    ) -> dict:
        return await asyncio.to_thread(
            self._sync.forget_time_range, start_time, end_time, mode,
        )

    async def undo(self) -> dict:
        return await asyncio.to_thread(self._sync.undo)

    async def preview(self, topic: str) -> list[dict]:
        return await asyncio.to_thread(self._sync.preview, topic)


class _AsyncProactiveAPI:
    __slots__ = ("_sync",)

    def __init__(self, sync_api) -> None:
        self._sync = sync_api

    async def suggest(
        self, current_content: str,
        current_emotion: EmotionalState | None = None,
        limit: int = 3,
    ) -> list[dict]:
        return await asyncio.to_thread(
            self._sync.suggest, current_content, current_emotion, limit,
        )

    async def suggest_for_returning_user(
        self, limit: int = 3, min_absence_hours: float = 24,
    ) -> list[dict]:
        return await asyncio.to_thread(
            self._sync.suggest_for_returning_user, limit, min_absence_hours,
        )


class _AsyncRapportAPI:
    __slots__ = ("_sync",)

    def __init__(self, sync_api) -> None:
        self._sync = sync_api

    async def assess(self) -> dict:
        return await asyncio.to_thread(self._sync.assess)

    async def get_level(self) -> str:
        return await asyncio.to_thread(self._sync.get_level)

    async def get_disclosure_history(self) -> list[dict]:
        return await asyncio.to_thread(self._sync.get_disclosure_history)


class AsyncCortexEngine:
    """Async wrapper around CortexEngine.

    Every method that touches storage, embeddings, or graph traversal
    runs in a thread pool so it never blocks the event loop.

    Construction is synchronous (CortexEngine.__init__ is fast enough),
    but use ``await AsyncCortexEngine.create(...)`` if you prefer a
    fully-async factory.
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
        self._engine = CortexEngine(
            config, storage=storage, embedder=embedder,
            ner=ner, emotion_detector=emotion_detector, llm=llm,
        )

    @classmethod
    async def create(
        cls,
        config: CortexConfig | None = None,
        *,
        storage: StorageBackend | None = None,
        embedder: Embedder | None = None,
        ner=None,
        emotion_detector=None,
        llm=None,
    ) -> AsyncCortexEngine:
        """Async factory — runs construction off the event loop."""
        return await asyncio.to_thread(
            cls, config, storage=storage, embedder=embedder,
            ner=ner, emotion_detector=emotion_detector, llm=llm,
        )

    # ========== Async Context Manager ==========

    async def __aenter__(self) -> AsyncCortexEngine:
        return self

    async def __aexit__(self, *args) -> None:
        await self.close()

    # ========== Session Management ==========

    async def start_session(self, session_id: str | None = None) -> str:
        return await asyncio.to_thread(self._engine.start_session, session_id)

    async def end_session(self) -> list[Memory]:
        return await asyncio.to_thread(self._engine.end_session)

    # ========== Message Storage ==========

    async def store_message(
        self,
        role: str,
        content: str,
        emotion: EmotionalState | None = None,
        metadata: dict | None = None,
    ) -> Memory | None:
        return await asyncio.to_thread(
            self._engine.store_message, role, content, emotion, metadata,
        )

    async def store_fact(
        self,
        fact: str,
        category: str = "",
        tags: set[str] | None = None,
    ) -> Memory:
        return await asyncio.to_thread(
            self._engine.store_fact, fact, category, tags,
        )

    # ========== Retrieval ==========

    async def recall(
        self,
        query: str,
        current_emotion: EmotionalState | None = None,
        max_results: int | None = None,
    ) -> list[RetrievalResult]:
        return await asyncio.to_thread(
            self._engine.recall, query, current_emotion, max_results,
        )

    async def recall_context(
        self,
        query: str,
        current_emotion: EmotionalState | None = None,
        max_tokens: int = 2000,
    ) -> str:
        return await asyncio.to_thread(
            self._engine.recall_context, query, current_emotion, max_tokens,
        )

    async def recall_time_window(
        self,
        start_time: float | None = None,
        end_time: float | None = None,
        limit: int = 20,
        memory_type: MemoryType | None = None,
    ) -> list[Memory]:
        return await asyncio.to_thread(
            self._engine.recall_time_window,
            start_time, end_time, limit, memory_type,
        )

    async def recall_session(self, session_id: str) -> list[Memory]:
        return await asyncio.to_thread(self._engine.recall_session, session_id)

    async def get_session_history(self, limit: int = 50) -> list[dict]:
        return await asyncio.to_thread(self._engine.get_session_history, limit)

    async def get_belief_history(self, category: str) -> list[dict]:
        return await asyncio.to_thread(self._engine.get_belief_history, category)

    # ========== User Profile ==========

    async def get_user_profile(self) -> dict[str, list[str]]:
        return await asyncio.to_thread(self._engine.get_user_profile)

    # ========== AI Identity ==========

    async def set_identity_trait(
        self, trait_name: str, trait_value: str, category: str = "personality",
    ) -> Memory:
        return await asyncio.to_thread(
            self._engine.set_identity_trait, trait_name, trait_value, category,
        )

    async def get_identity_trait(self, trait_name: str) -> str | None:
        return await asyncio.to_thread(self._engine.get_identity_trait, trait_name)

    async def get_all_identity_traits(self) -> dict[str, str]:
        return await asyncio.to_thread(self._engine.get_all_identity_traits)

    async def get_identity_context(self) -> str:
        return await asyncio.to_thread(self._engine.get_identity_context)

    async def get_emotional_profile(self) -> dict[str, float]:
        return await asyncio.to_thread(self._engine.get_emotional_profile)

    # ========== Relationships ==========

    async def get_person(self, name: str) -> dict | None:
        return await asyncio.to_thread(self._engine.get_person, name)

    async def get_all_people(self) -> list[dict]:
        return await asyncio.to_thread(self._engine.get_all_people)

    async def get_family(self) -> list[dict]:
        return await asyncio.to_thread(self._engine.get_family)

    async def get_stale_relationships(self, days: float = 90) -> list[dict]:
        return await asyncio.to_thread(self._engine.get_stale_relationships, days)

    async def get_emotional_triggers(self, tone: EmotionalTone) -> list[str]:
        return await asyncio.to_thread(self._engine.get_emotional_triggers, tone)

    # ========== Proactive Memory ==========

    async def suggest_memories(
        self,
        current_content: str,
        current_emotion: EmotionalState | None = None,
        limit: int = 3,
    ) -> list[dict]:
        return await asyncio.to_thread(
            self._engine.suggest_memories, current_content, current_emotion, limit,
        )

    async def suggest_for_returning_user(
        self, limit: int = 3, min_absence_hours: float = 24,
    ) -> list[dict]:
        return await asyncio.to_thread(
            self._engine.suggest_for_returning_user, limit, min_absence_hours,
        )

    # ========== Selective Forgetting ==========

    async def forget_topic(self, topic: str, mode: str = "suppress") -> dict:
        return await asyncio.to_thread(self._engine.forget_topic, topic, mode)

    async def forget_person(self, person_name: str, mode: str = "suppress") -> dict:
        return await asyncio.to_thread(self._engine.forget_person, person_name, mode)

    async def forget_time_range(
        self, start_time: float, end_time: float, mode: str = "suppress",
    ) -> dict:
        return await asyncio.to_thread(
            self._engine.forget_time_range, start_time, end_time, mode,
        )

    async def undo_forget(self) -> dict:
        return await asyncio.to_thread(self._engine.undo_forget)

    async def preview_forget(self, topic: str) -> list[dict]:
        return await asyncio.to_thread(self._engine.preview_forget, topic)

    # ========== Mood Tracking ==========

    async def get_mood_trend(self, days: int = 30) -> dict:
        return await asyncio.to_thread(self._engine.get_mood_trend, days)

    async def compare_mood_to_baseline(self, current_emotion: EmotionalState) -> dict:
        return await asyncio.to_thread(
            self._engine.compare_mood_to_baseline, current_emotion,
        )

    async def get_topic_mood_correlations(self) -> list[dict]:
        return await asyncio.to_thread(self._engine.get_topic_mood_correlations)

    # ========== Behavioral Habits ==========

    async def analyze_habits(self) -> dict:
        return await asyncio.to_thread(self._engine.analyze_habits)

    async def is_unusual_time(self) -> dict:
        return await asyncio.to_thread(self._engine.is_unusual_time)

    async def detect_frequency_change(self, recent_days: int = 14) -> dict:
        return await asyncio.to_thread(
            self._engine.detect_frequency_change, recent_days,
        )

    async def get_topic_schedule(self) -> list[dict]:
        return await asyncio.to_thread(self._engine.get_topic_schedule)

    # ========== Context Namespaces (sync — no I/O) ==========

    def set_context(self, namespace: str) -> None:
        self._engine.set_context(namespace)

    def get_context(self) -> str:
        return self._engine.get_context()

    def set_privacy_mode(self, mode: str) -> None:
        self._engine.set_privacy_mode(mode)

    # ========== Rapport / Trust ==========

    async def get_rapport(self) -> dict:
        return await asyncio.to_thread(self._engine.get_rapport)

    async def get_rapport_level(self) -> str:
        return await asyncio.to_thread(self._engine.get_rapport_level)

    async def get_disclosure_history(self) -> list[dict]:
        return await asyncio.to_thread(self._engine.get_disclosure_history)

    # ========== Calendar Awareness ==========

    async def store_event(
        self,
        title: str,
        month: int,
        day: int,
        recurring: bool = True,
        event_type: str = "custom",
    ) -> Memory | None:
        return await asyncio.to_thread(
            self._engine.store_event, title, month, day, recurring, event_type,
        )

    async def get_upcoming_events(self, within_days: int = 7) -> list[dict]:
        return await asyncio.to_thread(self._engine.get_upcoming_events, within_days)

    async def check_anniversary(self) -> dict | None:
        return await asyncio.to_thread(self._engine.check_anniversary)

    async def get_todays_activities(self) -> list[str]:
        return await asyncio.to_thread(self._engine.get_todays_activities)

    # ========== Smart Context Builder ==========

    async def build_context(
        self,
        query: str,
        current_emotion: EmotionalState | None = None,
        max_tokens: int = 3000,
        include_proactive: bool = True,
        include_recent: bool = False,
        recent_limit: int = 8,
    ) -> str:
        return await asyncio.to_thread(
            self._engine.build_context,
            query, current_emotion, max_tokens, include_proactive,
            include_recent, recent_limit,
        )

    # ========== Tag Search ==========

    async def search_by_tags(
        self, tags: list[str], limit: int = 50,
    ) -> list[Memory]:
        return await asyncio.to_thread(
            self._engine.search_by_tags, tags, limit,
        )

    # ========== Maintenance ==========

    async def consolidate(self) -> dict[str, int]:
        return await asyncio.to_thread(self._engine.consolidate)

    async def re_embed_all(self) -> dict[str, int]:
        return await asyncio.to_thread(self._engine.re_embed_all)

    async def get_stats(self) -> dict:
        return await asyncio.to_thread(self._engine.get_stats)

    async def get_growth_stats(self) -> dict:
        return await asyncio.to_thread(self._engine.get_growth_stats)

    async def export_user_data(self) -> dict[str, Any]:
        return await asyncio.to_thread(self._engine.export_user_data)

    def performance_report(self) -> str:
        return self._engine.performance_report()

    async def close(self) -> None:
        await asyncio.to_thread(self._engine.close)

    # ========== Sub-API Access ==========
    # Async wrappers around each sync sub-API. Every method that
    # touches storage runs via asyncio.to_thread() under the hood.

    @cached_property
    def identity(self) -> _AsyncIdentityAPI:
        return _AsyncIdentityAPI(self._engine.identity)

    @cached_property
    def people(self) -> _AsyncPeopleAPI:
        return _AsyncPeopleAPI(self._engine.people)

    @cached_property
    def mood(self) -> _AsyncMoodAPI:
        return _AsyncMoodAPI(self._engine.mood)

    @cached_property
    def habits(self) -> _AsyncHabitsAPI:
        return _AsyncHabitsAPI(self._engine.habits)

    @cached_property
    def calendar(self) -> _AsyncCalendarAPI:
        return _AsyncCalendarAPI(self._engine.calendar)

    @cached_property
    def forgetting(self) -> _AsyncForgettingAPI:
        return _AsyncForgettingAPI(self._engine.forgetting)

    @cached_property
    def proactive(self) -> _AsyncProactiveAPI:
        return _AsyncProactiveAPI(self._engine.proactive)

    @cached_property
    def rapport(self) -> _AsyncRapportAPI:
        return _AsyncRapportAPI(self._engine.rapport)

    @property
    def context(self):
        return self._engine.context
