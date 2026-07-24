"""
Cross-Session Mood Tracking

An entertainment AI that talks to someone over weeks and months should
notice emotional trends — not just per-message feelings, but patterns:

  "You've been really upbeat this week!"
  "You seem a bit down lately, everything okay?"
  "Looks like chatting about music always puts you in a good mood"

This goes beyond per-session emotional state (already tracked by the
emotional layer). This module:
1. Records a "mood snapshot" at the end of each session
2. Stores snapshots as lightweight SEMANTIC memories (very slow decay)
3. Detects trends by comparing recent snapshots to historical baseline
4. Identifies what topics/contexts correlate with mood shifts

The snapshots are intentionally compact — just enough signal to detect
trends without bloating the memory store.
"""

from __future__ import annotations

import time
from collections import Counter

from ..protocols import StorageBackend
from ..types import EmotionalState, EmotionalTone, Memory, MemoryType
from ..utils.ambient import is_ambient_memory
from ..utils.text import extract_keywords

_MOOD_TAG = "__mood_snapshot__"


class MoodTracker:
    """Tracks emotional trends across conversation sessions.

    Stores lightweight mood snapshots and provides trend analysis
    for cross-session emotional intelligence.
    """

    def __init__(self, storage: StorageBackend) -> None:
        self.storage = storage

    def record_session_mood(
        self,
        session_id: str,
        turns_content: list[str],
        emotions: list[EmotionalState],
        user_id: str = "default",
    ) -> Memory:
        """Record the emotional summary of a completed session.

        Called automatically at end_session(). Stores a compact
        mood snapshot as a SEMANTIC memory with special metadata.

        Args:
            session_id: The session that just ended
            turns_content: Content of the conversation turns (for topic extraction)
            emotions: Emotional states from the session's turns
            user_id: The user whose mood we're tracking

        Returns:
            The stored mood snapshot memory.
        """
        if not emotions:
            emotions = [EmotionalState()]

        # Compute session-level emotional summary
        avg_valence = sum(e.valence for e in emotions) / len(emotions)
        avg_arousal = sum(e.arousal for e in emotions) / len(emotions)
        peak_intensity = max(e.intensity() for e in emotions)

        # Dominant tone (most frequent)
        tone_counts: Counter = Counter()
        for e in emotions:
            tone_counts[e.tone] += 1
        dominant_tone = tone_counts.most_common(1)[0][0] if tone_counts else EmotionalTone.NEUTRAL

        # Emotional volatility (how much did mood swing within the session?)
        if len(emotions) >= 2:
            valence_diffs = [
                abs(emotions[i].valence - emotions[i - 1].valence)
                for i in range(1, len(emotions))
            ]
            volatility = sum(valence_diffs) / len(valence_diffs)
        else:
            volatility = 0.0

        # Extract topics discussed (for topic-mood correlation)
        all_content = " ".join(turns_content)
        topics = extract_keywords(all_content, top_k=10)

        # Build the snapshot
        snapshot_content = (
            f"Session mood: {dominant_tone.value}, "
            f"valence={avg_valence:.2f}, arousal={avg_arousal:.2f}"
        )

        metadata = {
            "mood_snapshot": True,
            "session_id": session_id,
            "avg_valence": avg_valence,
            "avg_arousal": avg_arousal,
            "peak_intensity": peak_intensity,
            "dominant_tone": dominant_tone.value,
            "volatility": volatility,
            "topics": topics,
            "turn_count": len(emotions),
        }

        memory = Memory(
            content=snapshot_content,
            summary=snapshot_content,
            memory_type=MemoryType.SEMANTIC,
            user_id=user_id,
            session_id=session_id,
            base_strength=0.6,
            decay_rate=0.005,  # Very slow decay — trends need long history
            emotion=EmotionalState(
                valence=avg_valence,
                arousal=avg_arousal,
                tone=dominant_tone,
            ),
            tags={_MOOD_TAG, dominant_tone.value},
            metadata=metadata,
        )

        keywords = [_MOOD_TAG, dominant_tone.value, "mood", "session_mood"]
        keywords.extend(topics[:5])
        self.storage.store_memory(memory, keywords=keywords)
        return memory

    def get_mood_trend(
        self,
        user_id: str = "default",
        days: int = 30,
    ) -> dict:
        """Analyze mood trend over the last N days.

        Returns:
            Dict with:
            - trend: "improving", "declining", "stable", or "volatile"
            - avg_valence: Average mood valence
            - recent_avg: Average of last 5 sessions
            - baseline_avg: Average of older sessions
            - dominant_tone: Most common emotional tone
            - volatility: How much mood swings between sessions
            - session_count: How many sessions in the window
            - detail: Human-readable description
        """
        snapshots = self._get_snapshots(user_id, days)
        if len(snapshots) < 2:
            return {
                "trend": "insufficient_data",
                "session_count": len(snapshots),
                "detail": "Need at least 2 sessions to detect a trend.",
            }

        # Sort by creation time (oldest first)
        snapshots.sort(key=lambda m: m.created_at)

        valences = [s.metadata.get("avg_valence", 0.0) for s in snapshots]
        arousals = [s.metadata.get("avg_arousal", 0.0) for s in snapshots]

        # Overall average
        avg_valence = sum(valences) / len(valences)
        avg_arousal = sum(arousals) / len(arousals)

        # Split into recent vs baseline
        split = max(1, len(valences) // 3)
        recent_valences = valences[-split:]
        baseline_valences = valences[:-split] if len(valences) > split else valences

        recent_avg = sum(recent_valences) / len(recent_valences)
        baseline_avg = sum(baseline_valences) / len(baseline_valences)

        # Detect trend
        diff = recent_avg - baseline_avg
        if diff > 0.15:
            trend = "improving"
        elif diff < -0.15:
            trend = "declining"
        else:
            # Check volatility
            if len(valences) >= 3:
                diffs = [abs(valences[i] - valences[i - 1]) for i in range(1, len(valences))]
                session_volatility = sum(diffs) / len(diffs)
                if session_volatility > 0.3:
                    trend = "volatile"
                else:
                    trend = "stable"
            else:
                trend = "stable"

        # Dominant tone across all sessions
        tone_counts: Counter = Counter()
        for s in snapshots:
            tone = s.metadata.get("dominant_tone", "neutral")
            tone_counts[tone] += 1
        dominant_tone = tone_counts.most_common(1)[0][0] if tone_counts else "neutral"

        # Build human-readable detail
        if trend == "improving":
            detail = f"Mood has been improving (baseline {baseline_avg:.2f} → recent {recent_avg:.2f})"
        elif trend == "declining":
            detail = f"Mood has been declining (baseline {baseline_avg:.2f} → recent {recent_avg:.2f})"
        elif trend == "volatile":
            detail = "Mood has been fluctuating significantly between sessions"
        else:
            detail = f"Mood has been stable around {avg_valence:.2f}"

        return {
            "trend": trend,
            "avg_valence": avg_valence,
            "avg_arousal": avg_arousal,
            "recent_avg": recent_avg,
            "baseline_avg": baseline_avg,
            "dominant_tone": dominant_tone,
            "session_count": len(snapshots),
            "detail": detail,
        }

    def compare_to_baseline(
        self,
        current_emotion: EmotionalState,
        user_id: str = "default",
    ) -> dict:
        """Compare a current emotional state to the user's historical baseline.

        Useful for: "You seem happier than usual today!"

        Returns:
            Dict with:
            - differs: bool — is current mood notably different from baseline?
            - direction: "happier", "sadder", "more_energetic", "calmer", or "similar"
            - magnitude: How different (0-1)
            - baseline_valence / baseline_arousal: Historical averages
            - detail: Human-readable description
        """
        snapshots = self._get_snapshots(user_id, days=60)
        if len(snapshots) < 3:
            return {
                "differs": False,
                "direction": "unknown",
                "magnitude": 0.0,
                "detail": "Not enough history to compare against.",
            }

        baseline_v = sum(
            s.metadata.get("avg_valence", 0.0) for s in snapshots
        ) / len(snapshots)
        baseline_a = sum(
            s.metadata.get("avg_arousal", 0.0) for s in snapshots
        ) / len(snapshots)

        v_diff = current_emotion.valence - baseline_v
        a_diff = current_emotion.arousal - baseline_a
        magnitude = (v_diff ** 2 + a_diff ** 2) ** 0.5

        differs = magnitude > 0.25

        # Determine direction
        if abs(v_diff) > abs(a_diff):
            direction = "happier" if v_diff > 0.1 else ("sadder" if v_diff < -0.1 else "similar")
        else:
            direction = "more_energetic" if a_diff > 0.1 else ("calmer" if a_diff < -0.1 else "similar")

        if not differs:
            direction = "similar"

        # Human-readable
        if direction == "happier":
            detail = "Current mood is notably more positive than usual"
        elif direction == "sadder":
            detail = "Current mood is more negative than usual"
        elif direction == "more_energetic":
            detail = "Current energy level is higher than usual"
        elif direction == "calmer":
            detail = "Current energy level is lower than usual"
        else:
            detail = "Current mood is close to the usual baseline"

        return {
            "differs": differs,
            "direction": direction,
            "magnitude": min(1.0, magnitude),
            "baseline_valence": baseline_v,
            "baseline_arousal": baseline_a,
            "detail": detail,
        }

    def get_topic_mood_correlations(
        self,
        user_id: str = "default",
        min_sessions: int = 3,
    ) -> list[dict]:
        """Find topics that correlate with positive or negative mood.

        "Chatting about music always cheers you up!"
        "Work talk tends to stress you out."

        Returns topics sorted by how strongly they correlate with mood,
        with the direction of correlation.
        """
        snapshots = self._get_snapshots(user_id, days=90)
        if len(snapshots) < min_sessions:
            return []

        # Build topic → valence mapping
        topic_valences: dict[str, list[float]] = {}
        for snap in snapshots:
            topics = snap.metadata.get("topics", [])
            valence = snap.metadata.get("avg_valence", 0.0)
            for topic in topics:
                if topic not in topic_valences:
                    topic_valences[topic] = []
                topic_valences[topic].append(valence)

        # Compute correlations
        overall_avg = sum(
            s.metadata.get("avg_valence", 0.0) for s in snapshots
        ) / len(snapshots)

        correlations = []
        for topic, valences in topic_valences.items():
            if len(valences) < min_sessions:
                continue
            topic_avg = sum(valences) / len(valences)
            diff = topic_avg - overall_avg

            if abs(diff) > 0.1:
                correlations.append({
                    "topic": topic,
                    "avg_valence_with_topic": topic_avg,
                    "overall_avg_valence": overall_avg,
                    "effect": "positive" if diff > 0 else "negative",
                    "magnitude": abs(diff),
                    "session_count": len(valences),
                })

        correlations.sort(key=lambda c: c["magnitude"], reverse=True)
        return correlations

    # === Internal ===

    def _get_snapshots(self, user_id: str, days: int) -> list[Memory]:
        """Get mood snapshots within a time window."""
        cutoff = time.time() - (days * 86400)
        if hasattr(self.storage, "get_mood_snapshots"):
            get_mood_snapshots = getattr(self.storage, "get_mood_snapshots")
            return [
                memory for memory in get_mood_snapshots(
                    user_id=user_id, since=cutoff, limit=500,
                )
                if not is_ambient_memory(memory)
            ]
        results = self.storage.search_by_keywords(
            [_MOOD_TAG], user_id=user_id, limit=500,
            include_archived=True,
            memory_type=MemoryType.SEMANTIC,
        )
        return [
            mem for mem, _score in results
            if (not is_ambient_memory(mem)
                and mem.metadata.get("mood_snapshot")
                and mem.created_at >= cutoff)
        ]
