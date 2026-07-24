"""
Calendar Awareness — Remembering Dates That Matter

Months ago a user says: "My birthday is March 15th."
Today is March 14th. A good companion says: "Hey, isn't your
birthday tomorrow? Happy early birthday!"

This layer:
  1. Extracts date mentions from conversation (birthdays, events, plans)
  2. Stores them as tagged SEMANTIC memories
  3. Checks for upcoming events and anniversaries on each session
  4. Detects the user's first-interaction anniversary
  5. Identifies recurring patterns ("Every Friday is movie night")

Date parsing is pure Python with regex — no dateutil needed.
Only handles explicit month-day patterns (not relative dates like
"next Tuesday") because those are ambiguous after the fact.
"""

from __future__ import annotations

import re
import time

from ..protocols import Embedder, StorageBackend
from ..types import Memory, MemoryType
from ..utils.ambient import is_ambient_memory
from ..utils.text import extract_keywords

_CALENDAR_TAG = "__calendar_event__"

_MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4,
    "may": 5, "june": 6, "july": 7, "august": 8,
    "september": 9, "october": 10, "november": 11, "december": 12,
    "jan": 1, "feb": 2, "mar": 3, "apr": 4,
    "jun": 6, "jul": 7, "aug": 8, "sep": 9, "sept": 9,
    "oct": 10, "nov": 11, "dec": 12,
}

_ORDINAL_STRIP = re.compile(r"(\d+)(?:st|nd|rd|th)")

# Birthday-specific patterns
_BIRTHDAY_PATTERNS = [
    re.compile(
        r"\bmy\s+birthday\s+(?:is\s+)?(?:on\s+)?("
        + "|".join(_MONTHS.keys())
        + r")\s+(\d{1,2})(?:st|nd|rd|th)?\b",
        re.I,
    ),
    re.compile(
        r"\bborn\s+(?:on\s+)?("
        + "|".join(_MONTHS.keys())
        + r")\s+(\d{1,2})(?:st|nd|rd|th)?\b",
        re.I,
    ),
]

# Recurring event patterns
_RECURRING_PATTERNS = [
    # "every [day]" patterns
    re.compile(
        r"\bevery\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)"
        r"\s+(?:is\s+|we\s+|i\s+)(.{5,60})",
        re.I,
    ),
    # "[day] is [activity] day/night"
    re.compile(
        r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday)s?"
        r"\s+(?:is|are)\s+(?:my\s+)?(.{3,40}?)(?:\s+(?:day|night))",
        re.I,
    ),
]


class CalendarAwareness:
    """Extracts, stores, and checks date-based events.

    Enables the AI to remember birthdays, plan mentions, detect
    anniversaries, and recognize recurring weekly patterns.
    """

    def __init__(self, storage: StorageBackend, embedder: Embedder) -> None:
        self.storage = storage
        self.embedder = embedder

    def extract_and_store_dates(
        self,
        content: str,
        user_id: str = "default",
    ) -> list[Memory]:
        """Scan a message for date mentions and store them.

        Called automatically during message ingestion.
        Returns list of new calendar event memories.
        """
        stored = []

        # Check for birthday mentions
        for pattern in _BIRTHDAY_PATTERNS:
            match = pattern.search(content)
            if match:
                month_str, day_str = match.groups()
                month = _MONTHS.get(month_str.lower())
                try:
                    day = int(_ORDINAL_STRIP.sub(r"\1", day_str))
                except (ValueError, TypeError):
                    continue
                if month and 1 <= day <= 31:
                    mem = self._store_event(
                        event_type="birthday",
                        month=month, day=day,
                        description=f"User's birthday: {month_str} {day}",
                        context=content,
                        user_id=user_id,
                        recurring=True,
                    )
                    if mem:
                        stored.append(mem)

        # Check for recurring weekly patterns
        for pattern in _RECURRING_PATTERNS:
            match = pattern.search(content)
            if match:
                day_name, activity = match.groups()
                mem = self._store_event(
                    event_type="recurring_weekly",
                    description=f"{day_name}: {activity.strip()}",
                    context=content,
                    user_id=user_id,
                    recurring=True,
                    extra_metadata={"weekday": day_name.lower()},
                )
                if mem:
                    stored.append(mem)

        return stored

    def _fetch_calendar_memories(
        self, user_id: str = "default",
    ) -> list[Memory]:
        """Fetch all calendar-tagged memories once (shared by multiple queries)."""
        results = self.storage.search_by_keywords(
            [_CALENDAR_TAG], user_id=user_id, limit=200,
            memory_type=MemoryType.SEMANTIC,
        )
        return [mem for mem, _score in results if not is_ambient_memory(mem)]

    def get_upcoming_events(
        self,
        user_id: str = "default",
        within_days: int = 7,
        _prefetched: list[Memory] | None = None,
    ) -> list[dict]:
        """Check for upcoming calendar events.

        Returns events happening within the next N days.
        Checks both one-time events and recurring annual events (birthdays).
        """
        calendar_mems = _prefetched or self._fetch_calendar_memories(user_id)

        now = time.time()
        today = time.localtime(now)
        current_month = today.tm_mon
        current_day = today.tm_mday

        upcoming = []
        for mem in calendar_mems:
            if not mem.metadata.get("calendar_event"):
                continue

            event_month = mem.metadata.get("event_month")
            event_day = mem.metadata.get("event_day")

            if event_month and event_day:
                days_until = self._days_until(
                    current_month, current_day, event_month, event_day,
                )
                if 0 <= days_until <= within_days:
                    upcoming.append({
                        "event_type": mem.metadata.get("event_type", ""),
                        "description": mem.metadata.get("event_description", mem.content),
                        "month": event_month,
                        "day": event_day,
                        "days_until": days_until,
                        "is_today": days_until == 0,
                        "memory_id": mem.id,
                    })

        upcoming.sort(key=lambda e: e["days_until"])
        return upcoming

    def check_first_anniversary(self, user_id: str = "default") -> dict | None:
        """Check if today is (near) the anniversary of the first interaction.

        "It's been exactly one year since we first talked!"

        Returns anniversary info if within 3 days, None otherwise.
        """
        sessions = self.storage.get_session_history(user_id=user_id, limit=500)
        if not sessions:
            return None

        # Find earliest session
        first_time = min(
            s["started_at"] for s in sessions if s.get("started_at")
        )

        now = time.time()
        days_since = (now - first_time) / 86400

        # Check for round anniversaries (1 year, 2 years, etc.)
        years = days_since / 365.25
        nearest_year = round(years)

        if nearest_year < 1:
            # Check for smaller milestones: 100 days, 6 months
            if abs(days_since - 100) <= 2:
                return {
                    "milestone": "100 days",
                    "days_since_first": round(days_since),
                    "first_interaction": first_time,
                    "is_today": abs(days_since - 100) < 1,
                }
            if abs(days_since - 182.5) <= 2:
                return {
                    "milestone": "6 months",
                    "days_since_first": round(days_since),
                    "first_interaction": first_time,
                    "is_today": abs(days_since - 182.5) < 1,
                }
            return None

        # Within 2 days of a year anniversary
        anniversary_days = nearest_year * 365.25
        if abs(days_since - anniversary_days) <= 2:
            return {
                "milestone": f"{nearest_year} year{'s' if nearest_year > 1 else ''}",
                "days_since_first": round(days_since),
                "first_interaction": first_time,
                "is_today": abs(days_since - anniversary_days) < 1,
            }

        return None

    def get_recurring_events(
        self, user_id: str = "default",
        _prefetched: list[Memory] | None = None,
    ) -> list[dict]:
        """Get all stored recurring events (weekly patterns).

        Returns things like "Friday: movie night", "Sunday: anime".
        """
        if _prefetched is not None:
            candidates = _prefetched
        else:
            results = self.storage.search_by_keywords(
                [_CALENDAR_TAG, "recurring_weekly"], user_id=user_id, limit=50,
                memory_type=MemoryType.SEMANTIC,
            )
            candidates = [mem for mem, _score in results]

        events = []
        for mem in candidates:
            if mem.metadata.get("event_type") == "recurring_weekly":
                events.append({
                    "description": mem.metadata.get("event_description", ""),
                    "weekday": mem.metadata.get("weekday", ""),
                    "memory_id": mem.id,
                })
        return events

    def is_recurring_day(
        self, user_id: str = "default",
        _prefetched: list[Memory] | None = None,
    ) -> list[str]:
        """Check if today matches any recurring weekly events.

        Returns list of activity descriptions for today's weekday.
        "It's Friday — movie night!"
        """
        today_weekday = time.strftime("%A").lower()
        events = self.get_recurring_events(user_id, _prefetched=_prefetched)
        return [
            e["description"] for e in events
            if e.get("weekday", "").lower() == today_weekday
        ]

    def store_event(
        self,
        title: str,
        month: int,
        day: int,
        user_id: str = "default",
        recurring: bool = True,
        event_type: str = "custom",
    ) -> Memory | None:
        """Programmatically store a calendar event.

        Args:
            title: Event description (e.g. "Emma's birthday")
            month: Month number (1-12)
            day: Day of month (1-31)
            user_id: User who owns this event
            recurring: Whether this repeats yearly
            event_type: Event category (e.g. "birthday", "custom")
        """
        if not 1 <= month <= 12:
            raise ValueError(f"month must be 1-12, got {month}")
        if not 1 <= day <= 31:
            raise ValueError(f"day must be 1-31, got {day}")
        return self._store_event(
            event_type=event_type,
            month=month,
            day=day,
            description=title,
            context=title,
            user_id=user_id,
            recurring=recurring,
        )

    # === Internal ===

    def _store_event(
        self,
        event_type: str,
        description: str,
        context: str,
        user_id: str,
        month: int | None = None,
        day: int | None = None,
        recurring: bool = False,
        extra_metadata: dict | None = None,
    ) -> Memory | None:
        """Store a calendar event as a SEMANTIC memory."""
        # Check for duplicates
        existing = self.storage.search_by_keywords(
            [_CALENDAR_TAG, event_type], user_id=user_id, limit=50,
            memory_type=MemoryType.SEMANTIC,
        )
        for mem, _score in existing:
            if (mem.metadata.get("event_type") == event_type
                    and mem.metadata.get("event_description") == description):
                return None  # Already stored

        metadata = {
            "calendar_event": True,
            "event_type": event_type,
            "event_description": description,
            "recurring": recurring,
        }
        if month is not None:
            metadata["event_month"] = month
        if day is not None:
            metadata["event_day"] = day
        if extra_metadata:
            metadata.update(extra_metadata)

        embedding = self.embedder.embed(description)
        self.embedder.update_idf(description)

        memory = Memory(
            content=description,
            summary=description,
            memory_type=MemoryType.SEMANTIC,
            user_id=user_id,
            base_strength=0.85,
            decay_rate=0.002,  # Very slow — dates are important
            embedding=embedding,
            tags={_CALENDAR_TAG, event_type},
            metadata=metadata,
        )

        keywords = [_CALENDAR_TAG, event_type]
        keywords.extend(extract_keywords(description, top_k=5))
        if extra_metadata and "weekday" in extra_metadata:
            keywords.append(extra_metadata["weekday"])
        self.storage.store_memory(memory, keywords=keywords)
        return memory

    @staticmethod
    def _days_until(
        current_month: int, current_day: int,
        target_month: int, target_day: int,
    ) -> int:
        """Calculate days until a target month/day (within the current year cycle).

        Returns 0 if today, positive for future, wraps around year boundary.
        Uses the current year's actual calendar to handle leap years.
        """
        import datetime
        today = datetime.date.today()
        current_date = datetime.date(today.year, current_month, current_day)
        try:
            target_date = datetime.date(today.year, target_month, target_day)
        except ValueError:
            target_date = datetime.date(today.year, target_month, min(target_day, 28))
        diff = (target_date - current_date).days
        if diff < 0:
            try:
                target_date = datetime.date(today.year + 1, target_month, target_day)
            except ValueError:
                target_date = datetime.date(today.year + 1, target_month, min(target_day, 28))
            diff = (target_date - current_date).days
        return diff
