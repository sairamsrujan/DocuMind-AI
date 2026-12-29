"""
DocuMind AI - Computer Module
Chooses light or better mode by the memory of this computer.
"""

import os
import sys
from functools import lru_cache
from typing import List

import yaml

MODES = ("light", "better")
# The models that write answers, best first. Better mode may use all of them.
LANGUAGE_MODELS = {"better": ["qwen2.5:7b", "qwen2:1.5b"], "light": ["qwen2:1.5b"]}

# A computer sold with 16 GB often reports a little less
_ENOUGH_GB = 15


@lru_cache(maxsize=1)
def settings() -> dict:
    """What config.yaml says."""
    with open(os.path.join(os.path.dirname(os.path.dirname(__file__)), "config.yaml"), encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def memory_gb() -> float:
    """How much memory this computer has. 0 if that can't be found out."""
    try:
        if sys.platform == "win32":
            import ctypes

            class Status(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                    (name, ctypes.c_ulonglong)
                    for name in ("total", "free", "total_page", "free_page", "total_virtual", "free_virtual", "more")
                ]

            status = Status(length=ctypes.sizeof(Status))
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
            return status.total / 1024 ** 3
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 1024 ** 3
    except (AttributeError, OSError, ValueError):
        return 0.0


def ollama_url(config: dict) -> str:
    """Where Ollama runs: the setting OLLAMA_URL, as in Docker, or else config.yaml."""
    address = os.environ.get("OLLAMA_URL") or ((config or {}).get("rag") or {}).get("ollama_url")
    return (address or "http://localhost:11434").rstrip("/")


def find_mode(config: dict) -> str:
    """"light" or "better": what config.yaml says, or what fits this computer."""
    chosen = str((config or {}).get("mode") or "auto").lower()
    if chosen in MODES:
        return chosen
    return "better" if memory_gb() >= _ENOUGH_GB else "light"


def best_language_model(installed: List[str], mode: str) -> str:
    """The best model for this mode that Ollama has. "" if it has none of them."""
    # Ollama calls a model without a version "name:latest"
    names = {name.removesuffix(":latest") for name in installed}
    return next((name for name in LANGUAGE_MODELS[mode] if name in names), "")
