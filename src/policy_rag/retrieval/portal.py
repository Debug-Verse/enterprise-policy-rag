"""Portal navigation directory (where do I go to do X?)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

from policy_rag.text import tokenize


@dataclass
class PortalLink:
    id: str
    name: str
    url: str
    description: str
    keywords: list[str]
    personal_data: bool = False
    related_doc_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


class PortalDirectory:
    def __init__(self, links: list[PortalLink]):
        self.links = links

    @classmethod
    def load(cls, path: Path) -> "PortalDirectory":
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return cls([PortalLink(**d) for d in data.get("links", [])])

    def match(self, query: str, personal_only: bool = False, top_k: int = 2) -> list[tuple[PortalLink, float]]:
        q = query.lower()
        q_tokens = set(tokenize(query))
        scored = []
        for link in self.links:
            if personal_only and not link.personal_data:
                continue
            score = 0.0
            for kw in link.keywords:
                if kw.lower() in q:
                    score += 1.0 + 0.5 * (len(kw.split()) - 1)  # multi-word phrase = stronger
            score += 0.25 * len(q_tokens & set(tokenize(link.name + " " + link.description)))
            if score > 0:
                scored.append((link, score))
        scored.sort(key=lambda x: -x[1])
        return scored[:top_k]
