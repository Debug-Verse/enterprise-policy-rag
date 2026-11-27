"""Append-only, hash-chained audit log.

Each record stores the SHA-256 of the previous record, so any edit or
deletion in the middle of the file breaks the chain and is detected by
:meth:`AuditLog.verify`. In production, ship these records to a WORM store
(e.g. S3 Object Lock) or a SIEM.
"""
from __future__ import annotations

import hashlib
import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

GENESIS = "0" * 64


class AuditLog:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._last_hash = self._read_last_hash()

    def _read_last_hash(self) -> str:
        if not self.path.exists():
            return GENESIS
        last = GENESIS
        with open(self.path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    last = json.loads(line)["hash"]
        return last

    @staticmethod
    def _digest(prev_hash: str, body: dict[str, Any]) -> str:
        payload = prev_hash + json.dumps(body, sort_keys=True, default=str)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def record(self, event: str, actor: str = "system", **details: Any) -> dict[str, Any]:
        with self._lock:
            body = {
                "ts": datetime.now(timezone.utc).isoformat(),
                "event": event,
                "actor": actor,
                "details": details,
                "prev_hash": self._last_hash,
            }
            body["hash"] = self._digest(self._last_hash, {k: v for k, v in body.items() if k != "hash"})
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(body, default=str) + "\n")
            self._last_hash = body["hash"]
            return body

    def read(self, event: str | None = None, limit: int | None = None) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        with open(self.path, encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh if line.strip()]
        if event:
            rows = [r for r in rows if r["event"] == event]
        return rows[-limit:] if limit else rows

    def verify(self) -> tuple[bool, int | None]:
        """Return (ok, first_bad_line_number)."""
        prev = GENESIS
        for i, row in enumerate(self.read(), start=1):
            body = {k: v for k, v in row.items() if k != "hash"}
            if row.get("prev_hash") != prev or self._digest(prev, body) != row.get("hash"):
                return False, i
            prev = row["hash"]
        return True, None
