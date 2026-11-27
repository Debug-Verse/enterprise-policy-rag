"""Shared text utilities: tokenisation, light stemming, sentence splitting."""
from __future__ import annotations

import re

STOPWORDS = frozenset(
    """a an the and or but if of to in on at by for with from as is are was were be been being
    do does did can could should would may might must shall will i me my we our you your he she it
    its they them their this that these those there here what which who whom when where why how
    about into over under than then so such not no nor only own same too very just also any all
    each few more most other some per up down out off again further once am have has had having
    please tell know want need get much many""".split()
)

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")
# split after . ! ? when the next sentence starts; never before a citation like "[2]"
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(]|\[(?!\d))")


def stem(token: str) -> str:
    """Tiny suffix stripper (good enough for BM25 on policy text).

    Swap for nltk's SnowballStemmer if you need something more rigorous.
    """
    for suffix in ("ations", "ation", "ments", "ment", "ings", "ing", "ies", "ied", "ly", "es", "ed", "s"):
        if len(token) > len(suffix) + 3 and token.endswith(suffix):
            if suffix in ("ies", "ied"):
                return token[: -len(suffix)] + "y"
            base = token[: -len(suffix)]
            # submitted -> submitt -> submit ; but keep 'll'/'ss' (bill, pass)
            if len(base) > 3 and base[-1] == base[-2] and base[-1] not in "lsaeiou":
                base = base[:-1]
            return base
    return token


def tokenize(text: str, keep_stopwords: bool = False) -> list[str]:
    tokens = TOKEN_RE.findall(text.lower())
    if not keep_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return [stem(t) for t in tokens]


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    return [s.strip() for s in SENTENCE_RE.split(text) if s.strip()]
