"""
NLP utilities — optional ML-powered text analysis.

All classes in this package guard their imports so Cortex stays
zero-dependency by default. Install the extras you need:

    pip install spacy
    python -m spacy download en_core_web_sm
"""

from __future__ import annotations

from .emotion import BuiltinEmotionDetector

try:
    from .ner import SpacyNER
except Exception:
    pass

try:
    from .emotion import TransformerEmotionDetector
except Exception:
    pass

__all__ = ["SpacyNER", "BuiltinEmotionDetector", "TransformerEmotionDetector"]
