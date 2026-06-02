"""Resolved runtime configuration (env-driven, with sensible defaults)."""
from __future__ import annotations

import os

# Repository root = two levels up from this file's package directory.
_PKG_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(_PKG_DIR))


def kb_dir() -> str:
    return os.getenv("KB_DIR", os.path.join(ROOT_DIR, "data", "knowledge_base"))


def web_dir() -> str:
    return os.path.join(ROOT_DIR, "web")


def top_k() -> int:
    return int(os.getenv("TOP_K", "4"))
