"""Shared text utilities: tokenisation and sentence splitting."""
import re

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "of", "to", "in", "on", "for", "and", "or", "with", "by", "at", "from",
    "as", "it", "its", "this", "that", "these", "those", "i", "you", "he",
    "she", "we", "they", "my", "your", "our", "their", "do", "does", "did",
    "what", "when", "where", "who", "how", "why", "can", "could", "should",
    "would", "may", "might", "must", "shall", "will", "if", "then", "than",
    "so", "such", "into", "about", "after", "before", "during", "per",
}

_token_re = re.compile(r"[a-z0-9]+")
_sentence_re = re.compile(r"(?<=[.!?])\s+")


def tokens(text: str) -> list[str]:
    return _token_re.findall(text.lower())


def content_tokens(text: str) -> list[str]:
    return [t for t in tokens(text) if t not in STOPWORDS and len(t) > 1]


def sentences(text: str) -> list[str]:
    parts = _sentence_re.split(text.strip())
    return [p.strip() for p in parts if p.strip()]
