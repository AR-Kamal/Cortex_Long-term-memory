"""
Sub-API Classes for CortexEngine

CortexEngine exposes 40+ methods across 10 domains. These sub-API
classes group related methods under named properties so callers can
use the organized interface:

    engine.identity.set_trait("name", "XOde")
    engine.mood.get_trend(days=14)
    engine.people.get_family()
    engine.forgetting.forget_topic("my ex")

instead of the flat surface:

    engine.set_identity_trait("name", "Xode")
    engine.get_mood_trend(days=14)
    engine.get_family()
    engine.forget_topic("my ex")

Both styles work — the flat methods remain for backward compatibility.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .config import CortexConfig
    from .layers.identity import IdentityLayer
    from .layers.relationship import RelationshipTracker
    from .layers.emotional import EmotionalLayer
    from .layers.mood_tracker import MoodTracker
    from .layers.habits import HabitTracker
    from .layers.calendar_aware import CalendarAwareness
    from .layers.forgetting import SelectiveForgetting
    from .layers.proactive import ProactiveMemory
    from .layers.rapport import RapportTracker
    from .layers.context_namespace import ContextNamespace
    from .types import EmotionalState, EmotionalTone, Memory


class IdentityAPI:
    """AI identity trait management.

    Usage:
        engine.identity.set_trait("name", "Xode")
        engine.identity.get_trait("name")  # "Xode"
        engine.identity.get_all_traits()   # {"name": "Xode", ...}
        engine.identity.get_context()      # formatted string for LLM prompt
    """

    __slots__ = ("_layer", "_config")

    def __init__(self, layer: IdentityLayer, config: CortexConfig) -> None:
        self._layer = layer
        self._config = config

    def set_trait(
        self, trait_name: str, trait_value: str, category: str = "personality",
    ) -> Memory:
        """Set an AI personality trait (never decays)."""
        return self._layer.set_trait(
            trait_name, trait_value, category, user_id=self._config.user_id,
        )

    def get_trait(self, trait_name: str) -> str | None:
        """Get the current value of an AI personality trait."""
        return self._layer.get_trait(trait_name, user_id=self._config.user_id)

    def get_all_traits(self) -> dict[str, str]:
        """Get all AI personality traits as {name: value}."""
        return self._layer.get_all_traits(user_id=self._config.user_id)

    def get_context(self) -> str:
        """Get formatted identity string for LLM prompt injection."""
        return self._layer.get_identity_context(user_id=self._config.user_id)


class PeopleAPI:
    """Relationship and people management.

    Usage:
        engine.people.get("Sarah")     # everything known about Sarah
        engine.people.get_all()        # all mentioned people
        engine.people.get_family()     # family members only
        engine.people.get_emotional_triggers(EmotionalTone.JOY)
    """

    __slots__ = ("_relationships", "_emotional", "_config")

    def __init__(
        self,
        relationships: RelationshipTracker,
        emotional: EmotionalLayer,
        config: CortexConfig,
    ) -> None:
        self._relationships = relationships
        self._emotional = emotional
        self._config = config

    def get(self, name: str) -> dict | None:
        """Get everything known about a person the user mentioned."""
        return self._relationships.get_person(name, user_id=self._config.user_id)

    def get_all(self) -> list[dict]:
        """Get all people the user has mentioned."""
        return self._relationships.get_all_people(user_id=self._config.user_id)

    def get_family(self) -> list[dict]:
        """Get the user's mentioned family members."""
        return self._relationships.get_people_by_category(
            "family", user_id=self._config.user_id,
        )

    def get_stale(self, days: float = 90) -> list[dict]:
        """Get people the user hasn't mentioned in a while."""
        return self._relationships.get_stale_relationships(
            days=days, user_id=self._config.user_id,
        )

    def get_emotional_triggers(self, tone: EmotionalTone) -> list[str]:
        """Get topics that tend to trigger a specific emotion."""
        return self._emotional.detect_triggers(tone, user_id=self._config.user_id)


class MoodAPI:
    """Mood tracking and emotional analysis.

    Usage:
        engine.mood.get_trend(days=14)
        engine.mood.compare_to_baseline(current_emotion)
        engine.mood.get_topic_correlations()
        engine.mood.get_emotional_profile()
    """

    __slots__ = ("_tracker", "_emotional", "_config")

    def __init__(
        self,
        tracker: MoodTracker,
        emotional: EmotionalLayer,
        config: CortexConfig,
    ) -> None:
        self._tracker = tracker
        self._emotional = emotional
        self._config = config

    def get_trend(self, days: int = 30) -> dict:
        """Get the user's mood trend over the last N days."""
        return self._tracker.get_mood_trend(
            user_id=self._config.user_id, days=days,
        )

    def compare_to_baseline(self, current_emotion: EmotionalState) -> dict:
        """Compare current emotion to the user's historical baseline."""
        return self._tracker.compare_to_baseline(
            current_emotion=current_emotion, user_id=self._config.user_id,
        )

    def get_topic_correlations(self) -> list[dict]:
        """Find topics that correlate with positive or negative mood."""
        return self._tracker.get_topic_mood_correlations(
            user_id=self._config.user_id,
        )

    def get_emotional_profile(self) -> dict[str, float]:
        """Get the user's emotional profile (distribution over tones)."""
        return self._emotional.get_emotional_profile(
            user_id=self._config.user_id,
        )


class HabitsAPI:
    """Behavioral habit analysis.

    Usage:
        engine.habits.analyze()
        engine.habits.is_unusual_time()
        engine.habits.detect_frequency_change()
        engine.habits.get_topic_schedule()
    """

    __slots__ = ("_layer", "_config")

    def __init__(self, layer: HabitTracker, config: CortexConfig) -> None:
        self._layer = layer
        self._config = config

    def analyze(self) -> dict:
        """Analyze the user's behavioral patterns."""
        return self._layer.analyze_habits(user_id=self._config.user_id)

    def is_unusual_time(self) -> dict:
        """Check if the current interaction time is unusual."""
        return self._layer.is_unusual_time(user_id=self._config.user_id)

    def detect_frequency_change(self, recent_days: int = 14) -> dict:
        """Detect if the user's visit frequency has changed."""
        return self._layer.detect_frequency_change(
            user_id=self._config.user_id, recent_days=recent_days,
        )

    def get_topic_schedule(self) -> list[dict]:
        """Find time-of-day preferences for different topics."""
        return self._layer.get_topic_schedule(user_id=self._config.user_id)


class CalendarAPI:
    """Calendar awareness — events, anniversaries, recurring activities.

    Usage:
        engine.calendar.get_upcoming_events(within_days=3)
        engine.calendar.check_anniversary()
        engine.calendar.get_todays_activities()
    """

    __slots__ = ("_layer", "_config")

    def __init__(self, layer: CalendarAwareness, config: CortexConfig) -> None:
        self._layer = layer
        self._config = config

    def get_upcoming_events(self, within_days: int = 7) -> list[dict]:
        """Check for upcoming birthdays, events, and anniversaries."""
        return self._layer.get_upcoming_events(
            user_id=self._config.user_id, within_days=within_days,
        )

    def store_event(
        self,
        title: str,
        month: int,
        day: int,
        recurring: bool = True,
        event_type: str = "custom",
    ) -> Memory | None:
        """Programmatically store a calendar event."""
        return self._layer.store_event(
            title=title, month=month, day=day,
            user_id=self._config.user_id,
            recurring=recurring, event_type=event_type,
        )

    def check_anniversary(self) -> dict | None:
        """Check if today is near a milestone anniversary."""
        return self._layer.check_first_anniversary(
            user_id=self._config.user_id,
        )

    def get_todays_activities(self) -> list[str]:
        """Check if today matches any recurring weekly events."""
        return self._layer.is_recurring_day(user_id=self._config.user_id)


class ForgettingAPI:
    """Selective forgetting — suppress or delete memories.

    Usage:
        engine.forgetting.forget_topic("my ex", mode="suppress")
        engine.forgetting.forget_person("Sarah")
        engine.forgetting.forget_time_range(start, end)
        engine.forgetting.undo()
        engine.forgetting.preview("my ex")
    """

    __slots__ = ("_layer", "_config")

    def __init__(self, layer: SelectiveForgetting, config: CortexConfig) -> None:
        self._layer = layer
        self._config = config

    def forget_topic(self, topic: str, mode: str = "suppress") -> dict:
        """Forget all memories related to a topic."""
        return self._layer.forget_topic(
            topic=topic, user_id=self._config.user_id, mode=mode,
        )

    def forget_person(self, person_name: str, mode: str = "suppress") -> dict:
        """Forget everything about a specific person."""
        return self._layer.forget_person(
            person_name=person_name, user_id=self._config.user_id, mode=mode,
        )

    def forget_time_range(
        self, start_time: float, end_time: float, mode: str = "suppress",
    ) -> dict:
        """Forget memories from a time range."""
        return self._layer.forget_time_range(
            start_time=start_time, end_time=end_time,
            user_id=self._config.user_id, mode=mode,
        )

    def undo(self) -> dict:
        """Undo the last suppression (restore recently suppressed memories)."""
        return self._layer.undo_forget(user_id=self._config.user_id)

    def preview(self, topic: str) -> list[dict]:
        """Preview what would be forgotten without actually doing it."""
        return self._layer.preview_forget(
            topic=topic, user_id=self._config.user_id,
        )


class ProactiveAPI:
    """Proactive memory suggestions — lateral connections and follow-ups.

    Usage:
        engine.proactive.suggest("I'm going to Rome!")
        engine.proactive.suggest_for_returning_user()
    """

    __slots__ = ("_proactive", "_mood", "_config")

    def __init__(
        self,
        proactive: ProactiveMemory,
        mood_tracker: MoodTracker,
        config: CortexConfig,
    ) -> None:
        self._proactive = proactive
        self._mood = mood_tracker
        self._config = config

    def suggest(
        self,
        current_content: str,
        current_emotion: EmotionalState | None = None,
        limit: int = 3,
    ) -> list[dict]:
        """Suggest memories the AI could proactively bring up.

        Mood-aware: suppresses sensitive memories when mood is declining.
        """
        trend = self._mood.get_mood_trend(
            user_id=self._config.user_id, days=14,
        )
        mood_trend = trend.get("trend")
        return self._proactive.suggest(
            current_content=current_content,
            user_id=self._config.user_id,
            limit=limit,
            current_emotion=current_emotion,
            mood_trend=mood_trend,
        )

    def suggest_for_returning_user(
        self, limit: int = 3, min_absence_hours: float = 24,
    ) -> list[dict]:
        """Suggest follow-up topics for a returning user.

        Mood-aware: suppresses sensitive memories when mood is declining.
        """
        trend = self._mood.get_mood_trend(
            user_id=self._config.user_id, days=14,
        )
        return self._proactive.suggest_for_returning_user(
            user_id=self._config.user_id,
            limit=limit,
            min_absence_hours=min_absence_hours,
            mood_trend=trend.get("trend"),
        )


class RapportAPI:
    """Rapport and trust level tracking.

    Usage:
        engine.rapport.assess()             # full rapport dict
        engine.rapport.get_level()          # "new", "acquaintance", etc.
        engine.rapport.get_disclosure_history()
    """

    __slots__ = ("_layer", "_config")

    def __init__(self, layer: RapportTracker, config: CortexConfig) -> None:
        self._layer = layer
        self._config = config

    def assess(self) -> dict:
        """Assess the current rapport level with the user."""
        return self._layer.assess_rapport(user_id=self._config.user_id)

    def get_level(self) -> str:
        """Quick rapport check: 'new', 'acquaintance', 'familiar', 'close'."""
        return self._layer.get_rapport_level(user_id=self._config.user_id)

    def get_disclosure_history(self) -> list[dict]:
        """Timeline of how the user's trust has deepened over time."""
        return self._layer.get_disclosure_history(
            user_id=self._config.user_id,
        )


class ContextAPI:
    """Memory namespace and privacy mode management.

    Usage:
        engine.context.set_namespace("game:minecraft")
        engine.context.namespace          # "game:minecraft"
        engine.context.set_privacy_mode("public")
    """

    __slots__ = ("_ns",)

    def __init__(self, context_ns: ContextNamespace) -> None:
        self._ns = context_ns

    def set_namespace(self, namespace: str) -> None:
        """Set the active memory namespace."""
        self._ns.set_active(namespace)

    @property
    def namespace(self) -> str:
        """Get the currently active namespace."""
        return self._ns.active

    def set_privacy_mode(self, mode: str) -> None:
        """Set privacy filtering mode ('public' or 'private')."""
        self._ns.set_privacy_mode(mode)
