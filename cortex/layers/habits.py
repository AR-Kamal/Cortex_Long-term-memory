"""
Behavioral Habit Detection — Learning the User's Rhythms

Think of a bartender who knows their regulars: "The usual? You're
here early today — everything alright?" That's what this layer does.

An AI companion that talks to someone over weeks and months can learn:
  - WHEN they show up (time-of-day, day-of-week patterns)
  - HOW OFTEN they visit (daily regular vs. occasional drop-in)
  - WHAT they talk about at different times (coding on weekdays,
    gaming on weekends, deep talks late at night)
  - WHEN something is unusual ("You're here at 3 AM — can't sleep?")

This isn't about surveillance — it's about the AI feeling like it
*knows* you. A companion that notices your patterns feels alive.

Implementation:
  Habits are derived from existing session history and mood snapshots.
  No extra storage needed — we analyze the timestamps and topics
  that are already being recorded. Detected habits are stored as
  SEMANTIC memories for use in context building.
"""

from __future__ import annotations

import math
import time
from collections import Counter, defaultdict

from ..types import Memory, MemoryType
from ..protocols import StorageBackend
from ..utils.text import extract_keywords


_HABIT_TAG = "__habit__"


class HabitTracker:
    """Detects behavioral patterns from session history.

    Analyzes WHEN users interact and WHAT they discuss to build
    a behavioral profile. This enables the AI to notice routines,
    detect unusual behavior, and calibrate its responses.
    """

    def __init__(self, storage: StorageBackend) -> None:
        self.storage = storage

    def analyze_habits(
        self,
        user_id: str = "default",
        min_sessions: int = 5,
    ) -> dict:
        """Run a full behavioral analysis on a user's interaction history.

        Returns a dict with:
        - schedule: typical interaction times (hour-of-day distribution)
        - weekly_pattern: day-of-week distribution
        - frequency: average sessions per week
        - typical_hours: list of hours the user is most active
        - topic_time_map: which topics come up at which times
        - session_count: total sessions analyzed
        """
        sessions = self.storage.get_session_history(user_id=user_id, limit=500)
        if len(sessions) < min_sessions:
            return {
                "session_count": len(sessions),
                "insufficient_data": True,
            }

        # Extract timestamps
        timestamps = [s["started_at"] for s in sessions if s.get("started_at")]
        if not timestamps:
            return {"session_count": 0, "insufficient_data": True}

        # Hour-of-day distribution
        hours = [self._hour_from_timestamp(ts) for ts in timestamps]
        hour_counts = Counter(hours)
        total = len(hours)
        schedule = {h: hour_counts.get(h, 0) / total for h in range(24)}

        # Day-of-week distribution (0=Monday, 6=Sunday)
        days = [self._weekday_from_timestamp(ts) for ts in timestamps]
        day_counts = Counter(days)
        day_names = ["monday", "tuesday", "wednesday", "thursday",
                     "friday", "saturday", "sunday"]
        weekly_pattern = {
            day_names[d]: day_counts.get(d, 0) / total for d in range(7)
        }

        # Typical hours (peaks in the distribution)
        typical_hours = self._find_peak_hours(hour_counts, total)

        # Frequency: sessions per week
        if len(timestamps) >= 2:
            time_span_days = (max(timestamps) - min(timestamps)) / 86400
            weeks = max(1, time_span_days / 7)
            frequency = len(timestamps) / weeks
        else:
            frequency = 0.0

        # Topic-time correlations from mood snapshots
        topic_time_map = self._analyze_topic_time(user_id)

        return {
            "schedule": schedule,
            "weekly_pattern": weekly_pattern,
            "frequency": round(frequency, 1),
            "typical_hours": typical_hours,
            "topic_time_map": topic_time_map,
            "session_count": len(sessions),
            "insufficient_data": False,
        }

    def is_unusual_time(
        self,
        user_id: str = "default",
        current_time: float | None = None,
        threshold: float = 0.05,
    ) -> dict:
        """Check if the current interaction time is unusual for this user.

        Returns:
        - unusual: bool — is this an uncommon time?
        - expected_probability: how likely this hour is (0-1)
        - detail: human-readable description
        - typical_hours: when the user usually shows up
        """
        current_time = current_time or time.time()
        current_hour = self._hour_from_timestamp(current_time)

        sessions = self.storage.get_session_history(user_id=user_id, limit=200)
        if len(sessions) < 10:
            return {
                "unusual": False,
                "detail": "Not enough history to judge.",
            }

        timestamps = [s["started_at"] for s in sessions if s.get("started_at")]
        hours = [self._hour_from_timestamp(ts) for ts in timestamps]
        hour_counts = Counter(hours)
        total = len(hours)

        # Probability of this hour (with smoothing to avoid 0.0)
        prob = (hour_counts.get(current_hour, 0) + 0.5) / (total + 12)

        typical_hours = self._find_peak_hours(hour_counts, total)
        unusual = prob < threshold

        if unusual:
            if current_hour < 6:
                detail = f"You're here at {current_hour}:00 — that's late even for you"
            elif current_hour < 12:
                detail = f"Morning visit at {current_hour}:00 — this is earlier than usual"
            else:
                detail = f"You don't usually show up at {current_hour}:00"
        else:
            detail = "This is around your usual time"

        return {
            "unusual": unusual,
            "expected_probability": round(prob, 3),
            "current_hour": current_hour,
            "typical_hours": typical_hours,
            "detail": detail,
        }

    def detect_frequency_change(
        self,
        user_id: str = "default",
        recent_days: int = 14,
    ) -> dict:
        """Detect if the user's visit frequency has changed recently.

        "You've been coming around more often lately!"
        or "I haven't seen you as much this week."

        Returns:
        - change: "more_frequent", "less_frequent", or "stable"
        - recent_rate: sessions per week (last N days)
        - baseline_rate: sessions per week (historical)
        - detail: human-readable description
        """
        sessions = self.storage.get_session_history(user_id=user_id, limit=500)
        if len(sessions) < 5:
            return {"change": "insufficient_data", "detail": "Need more history."}

        now = time.time()
        cutoff = now - (recent_days * 86400)

        recent = [s for s in sessions if s.get("started_at", 0) >= cutoff]
        older = [s for s in sessions if s.get("started_at", 0) < cutoff]

        if not older or not recent:
            return {"change": "insufficient_data", "detail": "Need both recent and older sessions."}

        # Compute rates (sessions per week)
        recent_weeks = max(0.5, recent_days / 7)
        recent_rate = len(recent) / recent_weeks

        older_timestamps = [s["started_at"] for s in older if s.get("started_at")]
        older_span = (max(older_timestamps) - min(older_timestamps)) / 86400
        older_weeks = max(1, older_span / 7)
        baseline_rate = len(older) / older_weeks

        if baseline_rate == 0:
            return {"change": "insufficient_data", "detail": "No baseline."}

        ratio = recent_rate / baseline_rate

        if ratio > 1.5:
            change = "more_frequent"
            detail = f"Visiting more often lately ({recent_rate:.1f}/week vs usual {baseline_rate:.1f}/week)"
        elif ratio < 0.6:
            change = "less_frequent"
            detail = f"Visiting less often ({recent_rate:.1f}/week vs usual {baseline_rate:.1f}/week)"
        else:
            change = "stable"
            detail = f"Visit frequency is normal ({recent_rate:.1f}/week)"

        return {
            "change": change,
            "recent_rate": round(recent_rate, 1),
            "baseline_rate": round(baseline_rate, 1),
            "detail": detail,
        }

    def get_topic_schedule(
        self,
        user_id: str = "default",
    ) -> list[dict]:
        """Find time-of-day preferences for different topics.

        "You usually talk about work in the evening but gaming late at night."

        Returns list of {topic, peak_hour, sessions} sorted by strength.
        """
        topic_hours = self._analyze_topic_time(user_id)
        results = []
        for topic, hour_dist in topic_hours.items():
            if not hour_dist:
                continue
            total = sum(hour_dist.values())
            if total < 3:
                continue  # Not enough data

            # Find peak hour for this topic
            peak_hour = max(hour_dist, key=hour_dist.get)
            peak_ratio = hour_dist[peak_hour] / total

            # Only report if there's a clear preference (>30% in one slot)
            if peak_ratio > 0.3:
                results.append({
                    "topic": topic,
                    "peak_hour": peak_hour,
                    "concentration": round(peak_ratio, 2),
                    "total_mentions": total,
                })

        results.sort(key=lambda r: r["concentration"], reverse=True)
        return results

    def get_current_topic_boosts(
        self,
        user_id: str = "default",
        current_hour: int | None = None,
        hour_window: int = 2,
    ) -> dict[str, float]:
        """Get topic boost weights based on the current time of day.

        Returns a {topic: boost} mapping for topics whose peak activity
        hour is within `hour_window` of the current hour. Boost values
        range from 0.0 to 1.0, scaled by the topic's time concentration.

        Used by the retriever to automatically weight memories toward
        topics the user typically discusses at this time of day.
        """
        if current_hour is None:
            current_hour = time.localtime().tm_hour

        schedule = self.get_topic_schedule(user_id=user_id)
        boosts: dict[str, float] = {}

        for entry in schedule:
            peak = entry["peak_hour"]
            # Circular hour distance (e.g., 23 and 1 are 2 apart, not 22)
            dist = min(abs(current_hour - peak), 24 - abs(current_hour - peak))
            if dist <= hour_window:
                # Closer to peak = higher boost; scaled by concentration
                proximity = 1.0 - (dist / (hour_window + 1))
                boosts[entry["topic"]] = round(proximity * entry["concentration"], 3)

        return boosts

    # === Internal ===

    def _analyze_topic_time(self, user_id: str) -> dict[str, dict[int, int]]:
        """Build a topic → {hour: count} map from mood snapshots."""
        from ..types import MemoryType
        results = self.storage.search_by_keywords(
            ["__mood_snapshot__"], user_id=user_id, limit=500,
            memory_type=MemoryType.SEMANTIC,
        )

        topic_hours: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))
        for mem, _score in results:
            if not mem.metadata.get("mood_snapshot"):
                continue
            topics = mem.metadata.get("topics", [])
            ts = mem.created_at
            hour = self._hour_from_timestamp(ts)
            for topic in topics:
                topic_hours[topic][hour] += 1

        return dict(topic_hours)

    @staticmethod
    def _hour_from_timestamp(ts: float) -> int:
        """Extract hour-of-day (0-23) from a Unix timestamp (local time)."""
        return time.localtime(ts).tm_hour

    @staticmethod
    def _weekday_from_timestamp(ts: float) -> int:
        """Extract weekday (0=Mon, 6=Sun) from a Unix timestamp."""
        return time.localtime(ts).tm_wday

    @staticmethod
    def _find_peak_hours(hour_counts: Counter, total: int) -> list[int]:
        """Find the hours where the user is most active."""
        if total == 0:
            return []
        avg = total / 24
        # Hours significantly above average
        peaks = [h for h, c in hour_counts.items() if c > avg * 1.5]
        peaks.sort(key=lambda h: hour_counts[h], reverse=True)
        return peaks[:5]
