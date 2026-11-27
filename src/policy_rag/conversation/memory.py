"""Session memory for multi-turn conversations.

In-process and bounded. For multiple API replicas, back this with Redis
(same interface) keyed by session id, with a TTL.
"""
from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass, field


@dataclass
class Turn:
    question: str
    standalone: str
    answer: str
    doc_keys: list[str] = field(default_factory=list)


class ConversationStore:
    def __init__(self, max_turns: int = 6):
        self.max_turns = max_turns
        self._sessions: dict[str, deque[Turn]] = {}
        self._owners: dict[str, str] = {}
        self._lock = threading.Lock()

    def history(self, session_id: str, user_id: str) -> list[Turn]:
        with self._lock:
            # A session is bound to the user who created it: no cross-user leakage.
            if self._owners.get(session_id, user_id) != user_id:
                return []
            return list(self._sessions.get(session_id, []))

    def add(self, session_id: str, user_id: str, turn: Turn) -> None:
        with self._lock:
            owner = self._owners.setdefault(session_id, user_id)
            if owner != user_id:
                return
            self._sessions.setdefault(session_id, deque(maxlen=self.max_turns)).append(turn)

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)
            self._owners.pop(session_id, None)
