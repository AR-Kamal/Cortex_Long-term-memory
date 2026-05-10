"""
Text processing utilities for the Cortex memory system.

Handles tokenization, keyword extraction, and text normalization.
Everything here is pure Python — no ML dependencies.
"""

from __future__ import annotations

import re
import math
from collections import Counter


# Common English stop words (kept small for speed)
STOP_WORDS = frozenset({
    "a", "an", "the", "is", "it", "in", "on", "at", "to", "for", "of",
    "and", "or", "but", "not", "this", "that", "with", "from", "by",
    "as", "be", "was", "were", "been", "are", "am", "do", "did", "does",
    "has", "had", "have", "will", "would", "could", "should", "may",
    "might", "can", "shall", "i", "you", "he", "she", "we", "they",
    "me", "him", "her", "us", "them", "my", "your", "his", "its",
    "our", "their", "what", "which", "who", "whom", "how", "when",
    "where", "why", "if", "then", "so", "just", "very", "too", "also",
    "no", "yes", "up", "out", "about", "into", "over", "after", "before",
})

# Pattern for splitting text into tokens
_WORD_PATTERN = re.compile(r"[a-zA-Z0-9']+")
_SENTENCE_PATTERN = re.compile(r'[.!?]+\s+|\n+')


def tokenize(text: str) -> list[str]:
    """Split text into lowercase word tokens."""
    return [w.lower() for w in _WORD_PATTERN.findall(text)]


def tokenize_no_stop(text: str) -> list[str]:
    """Tokenize with stop words removed."""
    return [w for w in tokenize(text) if w not in STOP_WORDS]


def extract_bigrams(tokens: list[str]) -> list[str]:
    """Extract word bigrams from a token list."""
    return [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens) - 1)]


def char_ngrams(text: str, min_n: int = 2, max_n: int = 4) -> list[str]:
    """Extract character n-grams from text.

    This is the core tokenization for the built-in embedder.
    Character n-grams are language-agnostic and handle typos well.
    """
    text = text.lower().strip()
    grams = []
    for n in range(min_n, max_n + 1):
        for i in range(len(text) - n + 1):
            grams.append(text[i:i + n])
    return grams


def extract_keywords(text: str, top_k: int = 10) -> list[str]:
    """Extract the most important keywords using TF heuristics.

    Simple but effective: frequent non-stop words that aren't too common.
    """
    tokens = tokenize_no_stop(text)
    if not tokens:
        return []

    counts = Counter(tokens)
    total = len(tokens)

    scored = []
    for word, count in counts.items():
        if len(word) < 2:
            continue
        tf = count / total
        # Favor medium-frequency terms (not too rare, not too common)
        length_bonus = min(len(word) / 10, 1.0)
        score = tf * length_bonus
        scored.append((word, score))

    scored.sort(key=lambda x: x[1], reverse=True)
    return [w for w, _ in scored[:top_k]]


def split_sentences(text: str) -> list[str]:
    """Split text into sentences."""
    sentences = _SENTENCE_PATTERN.split(text)
    return [s.strip() for s in sentences if s.strip()]


def text_similarity_quick(text1: str, text2: str) -> float:
    """Fast text similarity using Jaccard on token sets.

    Not as good as vector similarity but runs in microseconds.
    Used for quick filtering before expensive vector comparisons.
    """
    tokens1 = set(tokenize_no_stop(text1))
    tokens2 = set(tokenize_no_stop(text2))
    if not tokens1 or not tokens2:
        return 0.0
    intersection = tokens1 & tokens2
    union = tokens1 | tokens2
    return len(intersection) / len(union)


def compute_tfidf(
    documents: list[list[str]],
) -> list[dict[str, float]]:
    """Compute TF-IDF scores for a collection of tokenized documents."""
    n_docs = len(documents)
    if n_docs == 0:
        return []

    # Document frequency
    df: Counter = Counter()
    for doc in documents:
        df.update(set(doc))

    results = []
    for doc in documents:
        tf = Counter(doc)
        total = len(doc) if doc else 1
        tfidf = {}
        for term, count in tf.items():
            tf_score = count / total
            idf_score = math.log((n_docs + 1) / (df[term] + 1)) + 1
            tfidf[term] = tf_score * idf_score
        results.append(tfidf)
    return results


def compress_text(text: str, max_length: int = 200) -> str:
    """Compress text by keeping the most information-dense sentences.

    Used for creating memory summaries.
    """
    if len(text) <= max_length:
        return text

    sentences = split_sentences(text)
    if not sentences:
        return text[:max_length]

    # Score sentences by keyword density
    all_keywords = set(extract_keywords(text, top_k=20))
    scored = []
    for i, sent in enumerate(sentences):
        tokens = set(tokenize_no_stop(sent))
        keyword_overlap = len(tokens & all_keywords)
        # Favor earlier sentences and keyword-rich sentences
        position_bonus = 1.0 / (1 + i * 0.1)
        score = keyword_overlap * position_bonus
        scored.append((score, i, sent))

    scored.sort(reverse=True)

    # Build summary by adding sentences in original order until limit
    selected = sorted(scored, key=lambda x: x[1])
    summary_parts = []
    total_len = 0
    for _, _, sent in selected:
        if total_len + len(sent) + 2 > max_length:
            break
        summary_parts.append(sent)
        total_len += len(sent) + 2

    return ". ".join(summary_parts) if summary_parts else text[:max_length]
