"""
Sensory Buffer — Working Memory

The immediate conversation context. This is the "RAM" of the memory system.
It holds the current conversation turns and manages the transition from
short-term to long-term memory.

In neuroscience terms, this is the prefrontal cortex working memory system
that holds ~7 items and decides what gets encoded into long-term storage.
"""

from __future__ import annotations

from ..importance import ImportanceScorer
from ..types import ConversationTurn, EmotionalState, Memory, MemoryType
from ..utils.ambient import text_contains_ambient_marker
from ..utils.text import compress_text, extract_keywords


class SensoryBuffer:
    """Short-term working memory for the current conversation.

    Responsibilities:
    - Hold the active conversation turns
    - Score incoming messages for importance (filter noise from signal)
    - Detect when turns should become episodic memories
    - Summarize conversation segments
    - Track the emotional arc of the conversation
    """

    def __init__(
        self,
        max_size: int = 50,
        summary_threshold: int = 20,
        default_decay_rate: float = 0.05,
        reinforcement_bonus: float = 0.1,
    ) -> None:
        self.max_size = max_size
        self.summary_threshold = summary_threshold
        self._default_decay_rate = default_decay_rate
        self._reinforcement_bonus = reinforcement_bonus
        self._buffer: list[ConversationTurn] = []
        self._session_id: str = ""
        self._summaries: list[str] = []
        self._emotional_arc: list[EmotionalState] = []
        self._session_contents: list[str] = []
        self._importance_scorer = ImportanceScorer()
        self._noise_count: int = 0  # Track filtered messages for stats

    @property
    def current_session_id(self) -> str:
        return self._session_id

    @property
    def buffer_size(self) -> int:
        return len(self._buffer)

    def get_buffered_turns(self) -> list[ConversationTurn]:
        """Return a copy of the current buffer contents."""
        return list(self._buffer)

    def start_session(self, session_id: str) -> None:
        """Begin a new conversation session."""
        self._buffer.clear()
        self._summaries.clear()
        self._emotional_arc.clear()
        self._session_contents.clear()
        self._session_id = session_id

    def add_turn(self, turn: ConversationTurn) -> Memory | None:
        """Add a conversation turn to the buffer.

        Returns a Memory if the buffer decides this turn is worth
        encoding into long-term storage immediately. Returns None if
        the turn is buffered (or discarded as noise).

        The importance scorer filters messages:
        - NOISE ("lol", "hi", emotes) → discarded, never stored
        - LOW → buffered, may be summarized away
        - MEDIUM → buffered normally
        - HIGH → immediate encoding with boosted strength
        """
        turn.session_id = self._session_id

        # Ambient observations are retained for audit/optional future use but
        # must never be merged with addressed conversation or consolidated
        # into profile, relationship, calendar, or proactive memory.
        is_ambient = (
            bool(turn.metadata.get("ambient"))
            or bool(turn.metadata.get("quarantined"))
            or text_contains_ambient_marker(turn.content)
        )
        if is_ambient:
            turn.metadata["ambient"] = True
            turn.metadata["quarantined"] = True
            memory = self._turn_to_memory(turn)
            memory.tags.add("__ambient__")
            memory.base_strength = min(memory.base_strength, 0.2)
            return memory

        # Score importance BEFORE adding to buffer
        importance = self._importance_scorer.score(
            content=turn.content,
            role=turn.role,
            emotion=turn.emotion,
        )
        turn.metadata["importance"] = importance.score
        turn.metadata["importance_signals"] = importance.signals

        # Pure noise: track it but don't store
        if importance.is_noise:
            self._noise_count += 1
            return None

        self._buffer.append(turn)
        self._emotional_arc.append(turn.emotion)
        self._session_contents.append(turn.content)

        # If buffer is too full, summarize older turns
        if len(self._buffer) > self.max_size:
            return self._flush_oldest()

        # High importance: immediate encoding with boosted strength
        if importance.score >= 0.7:
            turn.metadata["immediate_encode"] = True
            mem = self._turn_to_memory(turn)
            mem.base_strength = importance.suggested_strength
            mem.metadata["immediate_encode"] = True
            mem.metadata["importance_signals"] = importance.signals
            # Tag sensitive memories — retrieval should handle with care
            if importance.is_sensitive:
                mem.metadata["sensitive"] = True
                mem.metadata["sensitive_topics"] = importance.sensitive_topics
                mem.tags.add("__sensitive__")
            return mem

        # Legacy check (covers emotional intensity not caught by scorer)
        if self._should_encode_immediately(turn):
            return self._turn_to_memory(turn)

        return None

    def get_recent_context(self, n: int = 10) -> list[ConversationTurn]:
        """Get the N most recent conversation turns."""
        return self._buffer[-n:]

    def get_full_context(self) -> str:
        """Get the full conversation context as text."""
        parts = list(self._summaries)
        for turn in self._buffer:
            parts.append(f"{turn.role}: {turn.content}")
        return "\n".join(parts)

    def get_emotional_arc(self) -> list[EmotionalState]:
        """Get all emotional states from this session (including flushed turns)."""
        return list(self._emotional_arc)

    def get_session_contents(self) -> list[str]:
        """Get all non-noise turn contents from this session (including flushed turns)."""
        return list(self._session_contents)

    def get_emotional_trajectory(self) -> EmotionalState:
        """Get the overall emotional state of the conversation.

        Weighted toward recent turns (recency bias).
        """
        if not self._emotional_arc:
            return EmotionalState()

        total_v, total_a, total_w = 0.0, 0.0, 0.0
        for i, state in enumerate(self._emotional_arc):
            # Exponential recency weighting
            weight = 1.5 ** i  # Later turns weighted more
            total_v += state.valence * weight
            total_a += state.arousal * weight
            total_w += weight

        if total_w == 0:
            return EmotionalState()

        return EmotionalState(
            valence=total_v / total_w,
            arousal=total_a / total_w,
        )

    def flush_all(self) -> list[Memory]:
        """Convert all buffered turns into memories.

        Called at end of session to ensure nothing is lost.
        Skips turns that were already immediately encoded during
        store_message() to avoid creating duplicate individual memories
        in short sessions (< 3 turns).
        """
        memories = []

        if len(self._buffer) < 3:
            for turn in self._buffer:
                if not turn.metadata.get("immediate_encode"):
                    memories.append(self._turn_to_memory(turn))
        else:
            # Group turns into conversation segments
            segments = self._segment_conversation()
            for segment in segments:
                memories.append(self._segment_to_memory(segment))

        self._buffer.clear()
        return memories

    def _should_encode_immediately(self, turn: ConversationTurn) -> bool:
        """Decide if a turn is important enough for immediate long-term encoding.

        Criteria (inspired by flashbulb memory research):
        - High emotional intensity (strong emotions create instant memories)
        - Contains personal information (names, preferences, etc.)
        - Explicitly asks to be remembered
        """
        # High emotional content
        if turn.emotion.intensity() > 0.7:
            return True

        content_lower = turn.content.lower()

        # Explicit "remember this" cues
        remember_cues = ["remember", "don't forget", "important", "my name is",
                         "i love", "i hate", "my favorite", "my birthday"]
        if any(cue in content_lower for cue in remember_cues):
            return True

        return False

    def _flush_oldest(self) -> Memory:
        """Summarize and flush the oldest half of the buffer."""
        half = len(self._buffer) // 2
        old_turns = self._buffer[:half]
        self._buffer = self._buffer[half:]

        # Create a summary of the flushed turns
        segment_text = "\n".join(f"{t.role}: {t.content}" for t in old_turns)
        summary = compress_text(segment_text, max_length=300)
        self._summaries.append(f"[Earlier in conversation: {summary}]")

        return self._segment_to_memory(old_turns)

    def _segment_conversation(self) -> list[list[ConversationTurn]]:
        """Split the buffer into topical segments.

        Uses a simple heuristic: segment when there's a significant
        topic shift (detected by keyword overlap between adjacent turns).
        """
        if len(self._buffer) <= 4:
            return [self._buffer]

        # Pre-compute keywords once per turn to avoid redundant extraction
        kw_cache = [
            set(extract_keywords(t.content, top_k=5)) for t in self._buffer
        ]

        segments: list[list[ConversationTurn]] = []
        current_segment: list[ConversationTurn] = [self._buffer[0]]

        for i in range(1, len(self._buffer)):
            prev_kw = kw_cache[i - 1]
            curr_kw = kw_cache[i]

            if prev_kw and curr_kw:
                overlap = len(prev_kw & curr_kw) / max(len(prev_kw | curr_kw), 1)
            else:
                overlap = 0.5

            if overlap < 0.15 and len(current_segment) >= 2:
                segments.append(current_segment)
                current_segment = [self._buffer[i]]
            else:
                current_segment.append(self._buffer[i])

        if current_segment:
            if len(current_segment) == 1 and segments:
                segments[-1].extend(current_segment)
            else:
                segments.append(current_segment)

        return segments

    def _turn_to_memory(self, turn: ConversationTurn) -> Memory:
        """Convert a single conversation turn into a Memory."""
        # Use importance-based strength if available, else emotion-based
        importance_score = turn.metadata.get("importance", 0.0)
        if importance_score >= 0.3:
            base_strength = 0.4 + 0.4 * importance_score
        else:
            base_strength = 0.5 + 0.3 * turn.emotion.intensity()

        return Memory(
            content=f"{turn.role}: {turn.content}",
            summary=compress_text(turn.content, max_length=100),
            memory_type=MemoryType.EPISODIC,
            created_at=turn.timestamp,
            emotion=turn.emotion,
            session_id=turn.session_id,
            base_strength=base_strength,
            decay_rate=self._default_decay_rate,
            reinforcement_bonus=self._reinforcement_bonus,
            tags=set(extract_keywords(turn.content, top_k=5)),
            metadata=turn.metadata,
        )

    def _segment_to_memory(self, turns: list[ConversationTurn]) -> Memory:
        """Convert a conversation segment into a single Memory.

        Preserves emotional arc metadata (peak, range, direction) so
        retrieval can distinguish a segment where the user went from
        angry to calm vs one that stayed neutral.
        """
        full_text = "\n".join(f"{t.role}: {t.content}" for t in turns)
        summary = compress_text(full_text, max_length=200)

        # Aggregate emotional state
        valences = [t.emotion.valence for t in turns]
        arousals = [t.emotion.arousal for t in turns]
        avg_valence = sum(valences) / len(valences)
        avg_arousal = sum(arousals) / len(arousals)

        # Emotional arc metadata
        peak_intensity = max(t.emotion.intensity() for t in turns)
        valence_range = max(valences) - min(valences)
        valence_direction = valences[-1] - valences[0] if len(valences) >= 2 else 0.0

        # Merge tags
        all_tags: set[str] = set()
        for t in turns:
            all_tags.update(extract_keywords(t.content, top_k=3))

        # Blend emotional and importance signals for base_strength
        importance_scores = [t.metadata.get("importance", 0.0) for t in turns]
        max_importance = max(importance_scores) if importance_scores else 0.0
        base_strength = 0.4 + 0.15 * abs(avg_valence) + 0.25 * max_importance

        metadata: dict = {}
        if peak_intensity > 0.3 or valence_range > 0.3:
            metadata["emotional_arc"] = {
                "peak_intensity": round(peak_intensity, 3),
                "valence_range": round(valence_range, 3),
                "direction": round(valence_direction, 3),
            }

        # Inherit importance_signals from constituent turns so rapport
        # depth filtering works on segment memories (not just single turns)
        all_signals: list[str] = []
        for t in turns:
            all_signals.extend(t.metadata.get("importance_signals", []))
        if all_signals:
            metadata["importance_signals"] = list(dict.fromkeys(all_signals))

        # Inherit sensitive flag if any constituent turn was sensitive
        if any(t.metadata.get("sensitive") for t in turns):
            metadata["sensitive"] = True
            sensitive_topics: list[str] = []
            for t in turns:
                sensitive_topics.extend(t.metadata.get("sensitive_topics", []))
            if sensitive_topics:
                metadata["sensitive_topics"] = list(dict.fromkeys(sensitive_topics))

        return Memory(
            content=full_text,
            summary=summary,
            memory_type=MemoryType.EPISODIC,
            created_at=turns[0].timestamp,
            emotion=EmotionalState(valence=avg_valence, arousal=avg_arousal),
            session_id=turns[0].session_id if turns else "",
            base_strength=base_strength,
            decay_rate=self._default_decay_rate,
            reinforcement_bonus=self._reinforcement_bonus,
            tags=all_tags,
            metadata=metadata,
        )
