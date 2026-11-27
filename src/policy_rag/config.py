"""Configuration loading.

Settings live in ``config/settings.yaml``. Any key can be overridden with an
environment variable ``POLICY_RAG__<SECTION>__<KEY>`` so the same image can run
in dev, CI (offline mode) and production (Claude + neural models).
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "settings.yaml"
ENV_PREFIX = "POLICY_RAG__"


def _coerce(value: str) -> Any:
    """Turn env-var strings into ints/floats/bools where obvious."""
    low = value.lower()
    if low in {"true", "false"}:
        return low == "true"
    for cast in (int, float):
        try:
            return cast(value)
        except ValueError:
            pass
    return value


class Settings:
    """Thin attribute-access wrapper around the nested settings dict."""

    def __init__(self, data: dict[str, Any], root: Path = PROJECT_ROOT):
        self._data = data
        self.root = root

    # settings.section("retrieval")["final_top_k"]
    def section(self, name: str) -> dict[str, Any]:
        return self._data.get(name, {})

    def get(self, section: str, key: str, default: Any = None) -> Any:
        return self._data.get(section, {}).get(key, default)

    def path(self, key: str) -> Path:
        """Resolve a path from the ``paths`` section relative to the project root."""
        p = Path(self._data["paths"][key])
        return p if p.is_absolute() else self.root / p

    def override(self, section: str, key: str, value: Any) -> "Settings":
        data = copy.deepcopy(self._data)
        data.setdefault(section, {})[key] = value
        return Settings(data, self.root)

    def as_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self._data)


def load_settings(path: str | Path | None = None, root: Path | None = None) -> Settings:
    cfg_path = Path(path) if path else Path(os.environ.get("POLICY_RAG_CONFIG", DEFAULT_CONFIG))
    with open(cfg_path, encoding="utf-8") as fh:
        data: dict[str, Any] = yaml.safe_load(fh) or {}

    for env_key, raw in os.environ.items():
        if not env_key.startswith(ENV_PREFIX):
            continue
        parts = env_key[len(ENV_PREFIX):].lower().split("__")
        if len(parts) != 2:
            continue
        section, key = parts
        data.setdefault(section, {})[key] = _coerce(raw)

    return Settings(data, root or PROJECT_ROOT)
