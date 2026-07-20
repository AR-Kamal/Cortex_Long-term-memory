"""
Message Importance Scoring

An entertainment AI companion that gets bombarded with messages.
On a Twitch stream: thousands of "lol", "hi", "pog" per hour, but
sprinkled in are messages that actually matter:

  "my dog just had puppies!"
  "I just got accepted to MIT"
  "remember, my name is Alex"
  "I'm going through a rough time"

This module scores every incoming message on how important it is to
remember. The score drives three decisions:

  HIGH (0.7+)  → Immediate encoding, high base_strength, priority recall
  MEDIUM (0.3-0.7) → Normal buffer processing
  LOW (0.0-0.3) → Stay in buffer, may be summarized away, low strength

Signals analyzed:
  1. Personal revelations (name, age, job, family, pets)
  2. Life events (promotion, death, birth, marriage, illness)
  3. Emotional intensity (strong feelings = flashbulb memories)
  4. Explicit memory requests ("remember this", "don't forget")
  5. Preferences and opinions ("I love", "I hate", "my favorite")
  6. Specificity (named entities, dates, numbers = more memorable)
  7. Questions about the AI (asking for consistency = AI should recall)
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .types import EmotionalState


# Precompile all patterns once at module load
_PERSONAL_PATTERNS = [
    (re.compile(r"\bmy name is\b", re.I), 0.9),
    (re.compile(r"\bi(?:'m| am) called\b", re.I), 0.9),
    (re.compile(r"\bi(?:'m| am) (\d+) years old\b", re.I), 0.8),
    (re.compile(r"\bmy birthday\b", re.I), 0.85),
    (re.compile(r"\bi was born\b", re.I), 0.8),
    (re.compile(r"\bi work (?:at|for|in)\b", re.I), 0.8),
    (re.compile(r"\bmy job\b", re.I), 0.75),
    (re.compile(r"\bi live in\b", re.I), 0.75),
    (re.compile(r"\bi(?:'m| am) from\b", re.I), 0.7),
    (re.compile(r"\bmy (?:wife|husband|partner|girlfriend|boyfriend|fianc[eé]+)\b", re.I), 0.85),
    (re.compile(r"\bmy (?:mom|dad|mother|father|sister|brother|son|daughter|grandm|grandp)\b", re.I), 0.8),
    (re.compile(r"\bmy (?:dog|cat|pet|bird|fish|hamster|rabbit)\b", re.I), 0.8),
    (re.compile(r"\bmy (?:friend|best friend|buddy)\b", re.I), 0.6),
]

_LIFE_EVENT_PATTERNS = [
    (re.compile(r"\bjust (?:got|received|had|found out)\b", re.I), 0.7),
    (re.compile(r"\b(?:died|passed away|passed on)\b", re.I), 0.95),
    (re.compile(r"\b(?:born|had a baby|pregnant|expecting)\b", re.I), 0.9),
    (re.compile(r"\b(?:married|engaged|wedding|divorced|broke up|breakup)\b", re.I), 0.85),
    (re.compile(r"\b(?:graduated|degree|diploma)\b", re.I), 0.8),
    (re.compile(r"\b(?:promoted|fired|laid off|hired|new job|quit my)\b", re.I), 0.85),
    (re.compile(r"\b(?:moved to|moving to|relocated)\b", re.I), 0.75),
    (re.compile(r"\b(?:surgery|hospital|diagnosed|cancer|illness|sick)\b", re.I), 0.9),
    (re.compile(r"\b(?:accident|emergency|ambulance)\b", re.I), 0.85),
    (re.compile(r"\b(?:adopted|rescued)\b", re.I), 0.7),
]

_MEMORY_REQUEST_PATTERNS = [
    (re.compile(r"\bremember (?:this|that|me)\b", re.I), 0.9),
    (re.compile(r"\bdon'?t forget\b", re.I), 0.9),
    (re.compile(r"\bthis is important\b", re.I), 0.85),
    (re.compile(r"\bkeep (?:this |that )?in mind\b", re.I), 0.8),
    (re.compile(r"\bi want you to (?:know|remember)\b", re.I), 0.85),
    (re.compile(r"\bplease (?:note|remember)\b", re.I), 0.8),
    (re.compile(r"\bnever forget\b", re.I), 0.9),
    (re.compile(r"\bfor future reference\b", re.I), 0.8),
]

_PREFERENCE_PATTERNS = [
    (re.compile(r"\bi (?:really )?(?:love|adore|enjoy)\b", re.I), 0.65),
    (re.compile(r"\bi (?:really )?(?:hate|dislike|can'?t stand|detest)\b", re.I), 0.65),
    (re.compile(r"\bmy favou?rite\b", re.I), 0.7),
    (re.compile(r"\bi(?:'m| am) (?:a fan of|into|obsessed with|passionate about)\b", re.I), 0.65),
    (re.compile(r"\bi(?:'m| am) (?:allergic|intolerant|sensitive) to\b", re.I), 0.8),
    (re.compile(r"\bi (?:always|never|usually)\b", re.I), 0.5),
]

_NOISE_PATTERNS = [
    re.compile(r"^(?:lol|lmao|haha|hehe|xd|gg|pog|kek|omg|bruh|rip|oof|nice|cool|wow|ok|yes|no|hi|hey|hello|bye|sup|yo|damn|true|based|cap|nah|yep|yea|yeah|nope|idk|idc|tbh|ngl|fr|smh|fml|w|l|f)\s*$", re.I),
    re.compile(r"^[^a-zA-Z0-9]{1,4}$"),  # Pure punctuation/emotes (not real words)
]

# Specificity signals: dates, numbers, proper nouns boost importance
_SPECIFICITY_PATTERNS = [
    (re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b"), 0.3),  # Dates
    (re.compile(r"\b(?:january|february|march|april|may|june|july|august|september|october|november|december) \d+\b", re.I), 0.3),
    (re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b"), 0.2),  # Multi-word proper nouns
]

# Sensitive topics — important to remember but must NOT be surfaced casually.
# These memories should only appear when the user brings up the topic,
# never in playful banter or casual conversation starters.
_SENSITIVE_PATTERNS = [
    re.compile(r"\b(?:died|passed away|passed on|death|funeral|mourning|grief|grieving)\b", re.I),
    re.compile(r"\b(?:cancer|tumor|chemo|terminal|diagnosed|illness|disease|chronic)\b", re.I),
    re.compile(r"\b(?:suicide|suicidal|self[- ]harm|depressed|depression|anxiety|panic attack)\b", re.I),
    re.compile(r"\b(?:abuse|abused|assault|trauma|ptsd|molest)\b", re.I),
    re.compile(r"\b(?:divorce|separated|broke up|breakup|cheated|affair)\b", re.I),
    re.compile(r"\b(?:miscarriage|stillborn|lost the baby|infertility)\b", re.I),
    re.compile(r"\b(?:fired|laid off|bankrupt|debt|homeless|evicted)\b", re.I),
    re.compile(r"\b(?:rehab|addiction|addict|sober|relapse|overdose)\b", re.I),
    re.compile(r"\b(?:arrest|prison|jail|court|lawsuit|custody)\b", re.I),
]


@dataclass
class ImportanceResult:
    """Result of scoring a message's importance."""
    score: float          # 0.0 to 1.0
    signals: list[str]    # Which patterns triggered
    is_noise: bool        # Definitely not worth storing
    suggested_strength: float  # Recommended base_strength for this memory
    is_sensitive: bool = False  # Contains sensitive topics (grief, health, etc.)
    sensitive_topics: list[str] | None = None  # Which sensitive patterns matched

    @property
    def level(self) -> str:
        if self.is_noise:
            return "noise"
        if self.score >= 0.7:
            return "high"
        if self.score >= 0.3:
            return "medium"
        return "low"


class ImportanceScorer:
    """Scores how important a message is to remember.

    Designed for high-throughput: all patterns are precompiled,
    scoring is a single pass over the text with no allocations.
    """

    def score(
        self,
        content: str,
        role: str = "user",
        emotion: EmotionalState | None = None,
    ) -> ImportanceResult:
        """Score a message's importance.

        Args:
            content: The message text
            role: "user" or "assistant"
            emotion: Emotional state of the message

        Returns:
            ImportanceResult with score, signals, and recommendations.
        """
        signals: list[str] = []
        max_score = 0.0

        # Fast noise check first — skip all other processing
        for pattern in _NOISE_PATTERNS:
            if pattern.match(content.strip()):
                return ImportanceResult(
                    score=0.0, signals=["noise"], is_noise=True,
                    suggested_strength=0.1,
                )

        # Assistant messages are less important to remember than user messages
        # (the AI's own words can be regenerated; the user's cannot)
        role_factor = 1.0 if role == "user" else 0.6

        # Pattern matching across all categories
        for pattern, weight in _PERSONAL_PATTERNS:
            if pattern.search(content):
                signals.append(f"personal:{pattern.pattern[:30]}")
                max_score = max(max_score, weight)

        for pattern, weight in _LIFE_EVENT_PATTERNS:
            if pattern.search(content):
                signals.append(f"life_event:{pattern.pattern[:30]}")
                max_score = max(max_score, weight)

        for pattern, weight in _MEMORY_REQUEST_PATTERNS:
            if pattern.search(content):
                signals.append(f"memory_request:{pattern.pattern[:30]}")
                max_score = max(max_score, weight)

        for pattern, weight in _PREFERENCE_PATTERNS:
            if pattern.search(content):
                signals.append(f"preference:{pattern.pattern[:30]}")
                max_score = max(max_score, weight)

        # Specificity bonus (additive, not max)
        specificity_bonus = 0.0
        for pattern, bonus in _SPECIFICITY_PATTERNS:
            if pattern.search(content):
                specificity_bonus += bonus
                signals.append("specific_detail")
        specificity_bonus = min(specificity_bonus, 0.3)

        # Emotional intensity (strong emotions create flashbulb memories)
        emotion_bonus = 0.0
        if emotion:
            intensity = emotion.intensity()
            if intensity > 0.5:
                emotion_bonus = intensity * 0.4
                signals.append(f"high_emotion:{intensity:.2f}")

        # Message length heuristic: longer messages tend to carry more info
        # (but cap the bonus to avoid gaming)
        length_bonus = min(len(content) / 500, 0.15) if len(content) > 50 else 0.0
        if length_bonus > 0.05:
            signals.append("detailed_message")

        # Sensitive topic detection
        is_sensitive = False
        sensitive_topics = []
        for pattern in _SENSITIVE_PATTERNS:
            match = pattern.search(content)
            if match:
                is_sensitive = True
                sensitive_topics.append(match.group(0).lower())
                signals.append(f"sensitive:{match.group(0).lower()}")

        # Sensitive content is always important to remember
        if is_sensitive and max_score < 0.7:
            max_score = max(max_score, 0.8)

        # Combine scores
        raw_score = max_score + specificity_bonus + emotion_bonus + length_bonus
        final_score = min(1.0, raw_score * role_factor)

        # Map score to suggested base_strength
        if final_score >= 0.7:
            suggested_strength = 0.8
        elif final_score >= 0.4:
            suggested_strength = 0.5 + 0.3 * final_score
        else:
            suggested_strength = 0.3 + 0.2 * final_score

        return ImportanceResult(
            score=final_score,
            signals=signals,
            is_noise=False,
            suggested_strength=suggested_strength,
            is_sensitive=is_sensitive,
            sensitive_topics=sensitive_topics or None,
        )
