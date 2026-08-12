"""Validated runtime configuration supplied through GitLab CI/CD variables."""

from __future__ import annotations

import math
import os


def _value(name: str) -> str:
    return os.environ.get(name, "").strip()


def positive_integer(name: str, default: int) -> int:
    """Return a positive integer override or the current repository default."""
    raw = _value(name)
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive integer, got {raw!r}") from exc
    if value <= 0 or str(value) != raw.lstrip("+"):
        raise ValueError(f"{name} must be a positive integer, got {raw!r}")
    return value


def positive_number(name: str, default: float) -> float:
    """Return a finite positive numeric override or the current default."""
    raw = _value(name)
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a finite positive number, got {raw!r}") from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number, got {raw!r}")
    return value


def boolean(name: str, default: bool = False) -> bool:
    """Parse only explicit true/false values, treating empty as the default."""
    raw = _value(name)
    if not raw:
        return default
    normalized = raw.lower()
    if normalized not in {"true", "false"}:
        raise ValueError(f"{name} must be true or false, got {raw!r}")
    return normalized == "true"


def target_board() -> str:
    """Return the sole end-to-end validated target board."""
    board = _value("TARGET_BOARD") or "zcu102"
    if board.lower() != "zcu102":
        raise ValueError(
            f"Unsupported TARGET_BOARD {board!r}; only 'zcu102' is validated end-to-end"
        )
    return "zcu102"


def reuse_factor() -> int:
    return positive_integer("REUSE_FACTOR", 1)


def clock_period_ns() -> float:
    return positive_number("CLOCK_PERIOD_NS", 5.0)


def clock_period_text() -> str:
    value = clock_period_ns()
    return f"{int(value) if value.is_integer() else value:g}ns"


def profiling_fifo_depth() -> int:
    return positive_integer("PROFILING_FIFO_DEPTH", 100_000)
