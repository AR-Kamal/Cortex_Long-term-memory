"""
Rapport & Trust Progression — The Deepening Relationship

Real relationships evolve. On day 1, you make small talk. On day 100,
you share things you haven't told anyone else. A good AI companion
should recognize where it stands in that arc and calibrate accordingly:

  LOW rapport → polite, curious, surface-level, ask open questions
  MEDIUM rapport → warmer, references shared history, jokes
  HIGH rapport → emotionally attuned, picks up subtle cues, shares back

This isn't about being manipulative — it's about not being *weird*.
An AI that's overly intimate with a stranger feels creepy.
An AI that's distant with a long-time regular feels cold.

Rapport is computed from real signals in the conversation history:

  1. Disclosure depth — what personal topics has the user shared?
     Level 0: greetings, small talk
     Level 1: interests, hobbies, opinions
     Level 2: job, location, pets, daily life
     Level 3: relationships, family, emotions
     Level 4: vulnerable disclosures (trauma, fears, secrets)

  2. Frequency — how often do they come back?

  3. Emotional openness — do they share negative emotions with the AI?

  4. Duration — how long has the relationship existed?

  5. Reciprocity — do they ask the AI personal questions?
     (implies they see the AI as a relatable entity)
"""

from __future__ import annotations

import math
import time
from collections import Counter

from ..protocols import StorageBackend
from ..types import Memory, MemoryType
from ..utils.ambient import is_ambient_memory

# Disclosure depth signals — maps importance scorer signals to depth levels
_DEPTH_SIGNALS = {
    # Level 1: Interests & opinions
    "preference": 1,
    # Level 2: Personal details
    "personal": 2,
    "specific_detail": 2,
    "detailed_message": 2,
    # Level 3: Relationships & emotions
    "life_event": 3,
    "high_emotion": 3,
    # Level 4: Vulnerable disclosures
    "sensitive": 4,
}

# Rapport thresholds
RAPPORT_LOW = 0.3
RAPPORT_MEDIUM = 0.6
RAPPORT_HIGH = 0.8

# Maximum disclosure depth allowed per rapport level.
# "new" users only see level 0-1 memories; "close" users see everything.
RAPPORT_DEPTH_LIMITS = {
    "new": 1,
    "acquaintance": 2,
    "familiar": 3,
    "close": 4,
}


def compute_memory_depth(mem) -> int:
    """Determine the disclosure depth of a single memory (0-4).

    Usable outside RapportTracker — called by retrieval filtering.

    Depth levels:
        0: greetings, small talk
        1: interests, hobbies, opinions
        2: job, location, pets, daily life
        3: relationships, family, emotions
        4: vulnerable disclosures (trauma, fears, secrets)
    """
    signals = mem.metadata.get("importance_signals", [])
    max_depth = 0

    for signal in signals:
        category = signal.split(":")[0] if ":" in signal else signal
        depth = _DEPTH_SIGNALS.get(category, 0)
        max_depth = max(max_depth, depth)

    if mem.metadata.get("sensitive"):
        max_depth = max(max_depth, 4)

    if mem.metadata.get("relationship_entry"):
        max_depth = max(max_depth, 3)

    return max_depth


class RapportTracker:
    """Measures and tracks the depth of the user-AI relationship.

    Rapport is a composite score (0.0 to 1.0) derived from multiple
    signals in the conversation history. It helps the AI calibrate
    how familiar vs. formal to be with each user.

    This is computed on-demand from existing data — no extra storage.
    Results are cached per-session since rapport changes at session
    granularity, not per-message.
    """

    def __init__(self, storage: StorageBackend) -> None:
        self.storage = storage
        self._cache: dict[str, dict] = {}

    def invalidate_cache(self, user_id: str | None = None) -> None:
        """Clear cached rapport results. Call on session boundaries."""
        if user_id is None:
            self._cache.clear()
        else:
            self._cache.pop(user_id, None)

    def assess_rapport(self, user_id: str = "default") -> dict:
        """Run a full rapport assessment for a user.

        Results are cached per user_id since rapport changes at session
        granularity. Call invalidate_cache() on session boundaries.

        Returns:
        - score: overall rapport (0.0 to 1.0)
        - level: "new", "acquaintance", "familiar", "close"
        - components: breakdown of what contributes to the score
        - detail: human-readable description
        - guidance: how the AI should calibrate its tone
        """
        if user_id in self._cache:
            return self._cache[user_id]

        sessions = self.storage.get_session_history(user_id=user_id, limit=200)
        all_memories = [
            memory for memory in self.storage.get_recent_memories(
                user_id=user_id, limit=300,
            )
            if not is_ambient_memory(memory)
        ]
        visible_session_ids = {
            memory.session_id for memory in all_memories if memory.session_id
        }
        sessions = [
            session for session in sessions
            if session.get("session_id") in visible_session_ids
        ]

        if not sessions:
            return self._new_user_result()

        # Component 1: Disclosure depth (0-1)
        max_depth, depth_distribution = self._analyze_disclosure_depth(all_memories)
        depth_score = min(1.0, max_depth / 4.0)

        # Component 2: Relationship duration (0-1)
        timestamps = [s["started_at"] for s in sessions if s.get("started_at")]
        if len(timestamps) >= 2:
            first_interaction = min(timestamps)
            days_known = (time.time() - first_interaction) / 86400
            # Logarithmic — big jump in first month, then gradually
            duration_score = min(1.0, math.log1p(days_known) / math.log1p(365))
        else:
            duration_score = 0.0

        # Component 3: Visit frequency (0-1)
        if len(timestamps) >= 2:
            time_span = (max(timestamps) - min(timestamps)) / 86400
            weeks = max(1, time_span / 7)
            sessions_per_week = len(sessions) / weeks
            # Regular visitors (3+/week) max out; occasional visitors score lower
            frequency_score = min(1.0, sessions_per_week / 5.0)
        else:
            frequency_score = 0.1

        # Component 4: Emotional openness (0-1)
        # Use count query first to avoid deserializing hundreds of memories
        # when there are few emotional memories
        emo_counts = self.storage.count_memories(user_id=user_id)
        emo_total = emo_counts.get("EMOTIONAL", 0)
        if emo_total > 0:
            emotional_memories = [
                memory for memory in self.storage.get_memories_by_type(
                    MemoryType.EMOTIONAL, user_id=user_id,
                    limit=min(emo_total, 200),
                )
                if not is_ambient_memory(memory)
            ]
            negative = sum(1 for m in emotional_memories if m.emotion and m.emotion.valence < -0.2)
            total = len(emotional_memories)
            openness_score = min(1.0, (negative / max(total, 1)) * 2 + total / 50)
        else:
            openness_score = 0.0

        # Component 5: Conversation richness (0-1)
        # Longer sessions and more memories = more invested
        avg_memories_per_session = len(all_memories) / max(len(sessions), 1)
        richness_score = min(1.0, avg_memories_per_session / 15.0)

        # Weighted combination
        score = (
            0.30 * depth_score
            + 0.20 * duration_score
            + 0.20 * frequency_score
            + 0.15 * openness_score
            + 0.15 * richness_score
        )
        score = min(1.0, score)

        # Determine level
        if score >= RAPPORT_HIGH:
            level = "close"
        elif score >= RAPPORT_MEDIUM:
            level = "familiar"
        elif score >= RAPPORT_LOW:
            level = "acquaintance"
        else:
            level = "new"

        # Generate guidance
        guidance = self._generate_guidance(level, depth_distribution)

        result = {
            "score": round(score, 3),
            "level": level,
            "components": {
                "disclosure_depth": round(depth_score, 3),
                "duration": round(duration_score, 3),
                "frequency": round(frequency_score, 3),
                "emotional_openness": round(openness_score, 3),
                "richness": round(richness_score, 3),
            },
            "max_disclosure_depth": max_depth,
            "days_known": round(
                (time.time() - min(timestamps)) / 86400, 1
            ) if timestamps else 0,
            "session_count": len(sessions),
            "detail": self._describe_rapport(level, score, len(sessions)),
            "guidance": guidance,
        }
        self._cache[user_id] = result
        return result

    def get_rapport_level(self, user_id: str = "default") -> str:
        """Quick rapport level check: 'new', 'acquaintance', 'familiar', 'close'."""
        result = self.assess_rapport(user_id)
        return result["level"]

    def get_disclosure_history(self, user_id: str = "default") -> list[dict]:
        """Get a timeline of how disclosure depth has progressed.

        Shows when the user first shared each depth level.
        Early-exits once all 4 depth levels have been found.
        """
        all_memories = [
            memory for memory in self.storage.get_recent_memories(
                user_id=user_id, limit=300,
            )
            if not is_ambient_memory(memory)
        ]
        all_memories.sort(key=lambda m: m.created_at)

        depth_names = {
            1: "interests", 2: "personal details",
            3: "relationships & emotions", 4: "vulnerable disclosures",
        }
        milestones = []
        seen_depths: set[int] = set()

        for mem in all_memories:
            depth = self._compute_memory_depth(mem)
            if depth > 0 and depth not in seen_depths:
                seen_depths.add(depth)
                milestones.append({
                    "depth": depth,
                    "label": depth_names.get(depth, f"level {depth}"),
                    "first_seen": mem.created_at,
                    "content_hint": (mem.summary or mem.content[:80]),
                })
                if len(seen_depths) == 4:
                    break

        return milestones

    # === Internal ===

    def _analyze_disclosure_depth(
        self, memories: list[Memory],
    ) -> tuple[int, dict[int, int]]:
        """Analyze the maximum and distribution of disclosure depth."""
        distribution: dict[int, int] = Counter()
        max_depth = 0

        for mem in memories:
            depth = self._compute_memory_depth(mem)
            distribution[depth] += 1
            max_depth = max(max_depth, depth)

        return max_depth, dict(distribution)

    def _compute_memory_depth(self, mem: Memory) -> int:
        """Determine the disclosure depth of a single memory."""
        return compute_memory_depth(mem)

    def _generate_guidance(
        self, level: str, depth_distribution: dict[int, int],
    ) -> str:
        """Generate tone-calibration guidance for the AI."""
        if level == "new":
            return (
                "This is a new interaction. Be warm but not overly familiar. "
                "Ask open questions. Don't reference shared history (there isn't any)."
            )
        elif level == "acquaintance":
            return (
                "User is becoming a regular. Reference past conversations when relevant. "
                "Match their energy level. Light humor is OK."
            )
        elif level == "familiar":
            return (
                "Established relationship. Use inside references, show you remember details. "
                "Be emotionally responsive. Comfortable with playful teasing."
            )
        else:  # close
            has_depth_4 = depth_distribution.get(4, 0) > 0
            if has_depth_4:
                return (
                    "Deep trust established — user has shared vulnerable topics. "
                    "Be emotionally attuned and supportive. Never dismiss or trivialize. "
                    "OK to gently check in on past concerns."
                )
            return (
                "Close relationship. Be genuine and direct. Reference shared history freely. "
                "Comfortable with deeper conversations. Don't be afraid of silence."
            )

    @staticmethod
    def _describe_rapport(level: str, score: float, sessions: int) -> str:
        """Human-readable rapport description."""
        descriptions = {
            "new": f"New relationship ({sessions} sessions, rapport {score:.2f})",
            "acquaintance": f"Growing acquaintance ({sessions} sessions, rapport {score:.2f})",
            "familiar": f"Familiar relationship ({sessions} sessions, rapport {score:.2f})",
            "close": f"Close relationship ({sessions} sessions, rapport {score:.2f})",
        }
        return descriptions.get(level, f"Rapport: {score:.2f}")

    @staticmethod
    def _new_user_result() -> dict:
        return {
            "score": 0.0,
            "level": "new",
            "components": {
                "disclosure_depth": 0.0,
                "duration": 0.0,
                "frequency": 0.0,
                "emotional_openness": 0.0,
                "richness": 0.0,
            },
            "max_disclosure_depth": 0,
            "days_known": 0,
            "session_count": 0,
            "detail": "First interaction — no history.",
            "guidance": (
                "Brand new user. Be welcoming and curious. "
                "Don't assume familiarity."
            ),
        }
