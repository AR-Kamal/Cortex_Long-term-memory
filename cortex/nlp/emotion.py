"""
Emotion Detection — Auto-detect emotional state from text.

Two implementations:
- BuiltinEmotionDetector: keyword-based, zero dependencies, fast (~0.1ms)
- TransformerEmotionDetector: HuggingFace pipeline, import-guarded, accurate

Both return EmotionalState(valence, arousal, tone) from raw text.
The builtin detector catches obvious signals ("I'm so happy!").
The transformer detector catches nuance ("I'm fine" = neutral vs masked sadness).

Usage:
    detector = BuiltinEmotionDetector()
    state = detector.detect("I just got promoted!")
    # EmotionalState(valence=0.8, arousal=0.7, tone=JOY)

    # Or via config (auto-created by engine):
    config = CortexConfig(emotion=EmotionConfig(auto_detect=True))
"""

from __future__ import annotations

import re
from typing import Any

from ..types import EmotionalState, EmotionalTone


# Keyword lists mapped to (tone, valence, arousal). Words are checked
# as whole-word boundaries (\b...\b). The detector picks the tone
# with the most keyword hits, weighted by position in the list.

_EMOTION_KEYWORDS: dict[EmotionalTone, tuple[float, float, list[str]]] = {
    EmotionalTone.JOY: (0.8, 0.6, [
        "happy", "joy", "excited", "thrilled", "delighted", "ecstatic",
        "wonderful", "amazing", "fantastic", "love", "loved", "loving",
        "glad", "cheerful", "elated", "overjoyed", "blissful",
        "grateful", "thankful", "blessed", "proud", "awesome",
        "great", "excellent", "brilliant", "perfect", "beautiful",
        "celebrate", "celebrating", "yay", "woohoo", "hooray",
        "laughing", "hilarious", "funny", "enjoying", "fun",
    ]),
    EmotionalTone.SADNESS: (-0.7, 0.3, [
        "sad", "depressed", "miserable", "heartbroken", "devastated",
        "grief", "grieving", "mourning", "crying", "cried", "tears",
        "lonely", "alone", "isolated", "hopeless", "helpless",
        "disappointed", "crushed", "hurt", "hurting", "painful",
        "miss", "missing", "lost", "gone", "died", "death",
        "sorrow", "melancholy", "gloomy", "unhappy", "upset",
        "regret", "sorry", "apologize", "broke", "broken",
    ]),
    EmotionalTone.ANGER: (-0.6, 0.8, [
        "angry", "furious", "enraged", "livid", "outraged",
        "frustrated", "annoyed", "irritated", "mad", "pissed",
        "hate", "hating", "despise", "resent", "resentful",
        "disgusted", "disgusting", "infuriated", "hostile",
        "rage", "raging", "fuming", "seething", "bitter",
        "unfair", "unjust", "ridiculous", "stupid", "idiotic",
    ]),
    EmotionalTone.FEAR: (-0.5, 0.7, [
        "scared", "afraid", "terrified", "frightened", "panicking",
        "anxious", "nervous", "worried", "dread", "dreading",
        "fearful", "horrified", "horror", "phobia", "paranoid",
        "panic", "trembling", "shaking", "alarmed", "uneasy",
        "stressed", "overwhelmed", "intimidated", "threatened",
    ]),
    EmotionalTone.SURPRISE: (0.2, 0.8, [
        "surprised", "shocked", "astonished", "stunned", "amazed",
        "unexpected", "unbelievable", "incredible", "wow",
        "whoa", "omg", "can't believe", "no way", "mind blown",
        "speechless", "baffled", "bewildered", "startled",
    ]),
    EmotionalTone.TRUST: (0.6, 0.3, [
        "trust", "trusting", "reliable", "dependable", "loyal",
        "honest", "sincere", "genuine", "faithful", "devoted",
        "safe", "secure", "comfortable", "confident", "certain",
        "support", "supporting", "supportive", "caring", "kind",
    ]),
    EmotionalTone.ANTICIPATION: (0.4, 0.6, [
        "excited", "looking forward", "can't wait", "eager",
        "anticipating", "expecting", "planning", "preparing",
        "hoping", "hopeful", "optimistic", "curious",
        "wondering", "interested", "intrigued", "soon",
    ]),
}

_COMPILED_PATTERNS: dict[EmotionalTone, tuple[float, float, list[re.Pattern]]] = {}

for _tone, (_v, _a, _words) in _EMOTION_KEYWORDS.items():
    _COMPILED_PATTERNS[_tone] = (
        _v, _a,
        [re.compile(rf"\b{re.escape(w)}\b", re.I) for w in _words],
    )

# Negation words that flip valence/tone
_NEGATION = re.compile(
    r"\b(?:not|no|don'?t|doesn'?t|didn'?t|won'?t|can'?t|couldn'?t|never|neither|nor|isn'?t|aren'?t|wasn'?t|weren'?t)\b",
    re.I,
)

# How far back (in chars) a negation can flip a keyword
_NEGATION_WINDOW = 5


class BuiltinEmotionDetector:
    """Keyword-based emotion detector. Zero dependencies.

    Scans text for emotion keywords, counts hits per tone,
    and returns the dominant emotion. Handles basic negation
    ("not happy" -> not JOY). Fast (~0.1ms per call).
    """

    def detect(self, text: str) -> EmotionalState:
        if not text or not text.strip():
            return EmotionalState()

        text_lower = text.lower()
        neg_positions = [m.end() for m in _NEGATION.finditer(text_lower)]

        scores: dict[EmotionalTone, float] = {}

        for tone, (base_v, base_a, patterns) in _COMPILED_PATTERNS.items():
            score = 0.0
            for pat in patterns:
                for match in pat.finditer(text_lower):
                    negated = any(
                        0 <= match.start() - neg_end <= _NEGATION_WINDOW
                        for neg_end in neg_positions
                    )
                    if not negated:
                        score += 1.0
            if score > 0:
                scores[tone] = score

        if not scores:
            return EmotionalState()

        best_tone = max(scores, key=scores.get)  # type: ignore[arg-type]
        best_score = scores[best_tone]
        base_v, base_a, _ = _COMPILED_PATTERNS[best_tone]

        # Scale intensity by hit count (1 hit = moderate, 3+ = strong)
        intensity = min(1.0, best_score / 3.0)
        valence = base_v * intensity
        arousal = base_a * intensity

        return EmotionalState(valence=valence, arousal=arousal, tone=best_tone)


# Label-to-tone mapping for the default transformer model
# (j-hartmann/emotion-english-distilroberta-base)
_DEFAULT_LABEL_MAP: dict[str, tuple[EmotionalTone, float, float]] = {
    "joy": (EmotionalTone.JOY, 0.8, 0.6),
    "sadness": (EmotionalTone.SADNESS, -0.7, 0.3),
    "anger": (EmotionalTone.ANGER, -0.6, 0.8),
    "fear": (EmotionalTone.FEAR, -0.5, 0.7),
    "surprise": (EmotionalTone.SURPRISE, 0.2, 0.8),
    "disgust": (EmotionalTone.ANGER, -0.5, 0.6),  # map to closest tone
    "neutral": (EmotionalTone.NEUTRAL, 0.0, 0.1),
}


class TransformerEmotionDetector:
    """Transformer-based emotion detector using HuggingFace pipeline.

    Uses a text-classification model to detect emotion from text.
    The default model (j-hartmann/emotion-english-distilroberta-base)
    classifies into: anger, disgust, fear, joy, neutral, sadness, surprise.

    Requires: pip install transformers torch

    The model downloads automatically on first use (~330MB).
    """

    def __init__(
        self,
        model_name: str = "j-hartmann/emotion-english-distilroberta-base",
        device: str = "cpu",
        label_map: dict[str, tuple[EmotionalTone, float, float]] | None = None,
    ) -> None:
        try:
            from transformers import pipeline
        except ImportError:
            raise ImportError(
                "TransformerEmotionDetector requires the transformers package.\n"
                "Install with: pip install transformers torch"
            ) from None

        device_int = -1 if device == "cpu" else 0
        self._pipeline = pipeline(
            "text-classification",
            model=model_name,
            device=device_int,
            top_k=None,
            truncation=True,
        )
        self._label_map = label_map or _DEFAULT_LABEL_MAP
        self.model_name = model_name

    def detect(self, text: str) -> EmotionalState:
        if not text or not text.strip():
            return EmotionalState()

        results = self._pipeline(text[:512])
        if not results:
            return EmotionalState()

        # results is a list of dicts: [{"label": "joy", "score": 0.95}, ...]
        scores = results[0] if isinstance(results[0], list) else results
        best = max(scores, key=lambda x: x["score"])

        label = best["label"].lower()
        confidence = best["score"]

        if label not in self._label_map:
            return EmotionalState()

        tone, base_v, base_a = self._label_map[label]
        valence = base_v * confidence
        arousal = base_a * confidence

        return EmotionalState(valence=valence, arousal=arousal, tone=tone)

    def detect_batch(self, texts: list[str]) -> list[EmotionalState]:
        if not texts:
            return []

        # Handle empty texts
        non_empty = [(i, t) for i, t in enumerate(texts) if t and t.strip()]
        if not non_empty:
            return [EmotionalState()] * len(texts)

        truncated = [t[:512] for _, t in non_empty]
        all_results = self._pipeline(truncated)

        out: list[EmotionalState] = [EmotionalState()] * len(texts)
        for (idx, _), result in zip(non_empty, all_results):
            scores = result if isinstance(result, list) else [result]
            best = max(scores, key=lambda x: x["score"])
            label = best["label"].lower()
            confidence = best["score"]
            if label in self._label_map:
                tone, base_v, base_a = self._label_map[label]
                out[idx] = EmotionalState(
                    valence=base_v * confidence,
                    arousal=base_a * confidence,
                    tone=tone,
                )
        return out
