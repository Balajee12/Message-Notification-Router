"""
utils.py
--------
Shared, stateless utility functions used across multiple modules.

Rules:
  - No imports from other project modules (avoids circular deps).
  - No I/O, no pandas, no LLM calls.
  - Every function is a pure transformation: same input → same output.
  - Kept small so each function can be unit-tested in isolation.
"""

from __future__ import annotations

import re
from datetime import datetime, time
from typing import Optional


# ---------------------------------------------------------------------------
# Do-Not-Disturb (DND) window parsing
# ---------------------------------------------------------------------------

_DND_PATTERN = re.compile(
    r"^(\d{1,2}):(\d{2})\s*-\s*(\d{1,2}):(\d{2})$"
)


def parse_dnd_window(raw: str) -> Optional[tuple[time, time]]:
    """Parse a DND window string into a (start, end) time pair.

    The window may span midnight (e.g. ``"22:00-07:00"``).

    Args:
        raw: A string like ``"22:00-07:00"`` or ``"23:30-07:30"``.

    Returns:
        A ``(start_time, end_time)`` tuple, or ``None`` if the string
        cannot be parsed.

    Examples:
        >>> parse_dnd_window("22:00-07:00")
        (datetime.time(22, 0), datetime.time(7, 0))
        >>> parse_dnd_window("bad")
        None
    """
    if not raw or not isinstance(raw, str):
        return None
    m = _DND_PATTERN.match(raw.strip())
    if not m:
        return None
    sh, sm, eh, em = (int(x) for x in m.groups())
    try:
        return time(sh, sm), time(eh, em)
    except ValueError:
        return None


def is_within_dnd_window(
    dt: datetime,
    dnd_window: Optional[tuple[time, time]],
) -> bool:
    """Return True when *dt* falls inside the DND window.

    Correctly handles windows that span midnight (start > end).

    Args:
        dt:         The timestamp to test (only the time component is used).
        dnd_window: A ``(start, end)`` pair from :func:`parse_dnd_window`,
                    or ``None`` (in which case the function returns ``False``).

    Returns:
        ``True`` if *dt* is inside the quiet window, ``False`` otherwise.

    Examples:
        >>> from datetime import datetime, time
        >>> win = (time(22, 0), time(7, 0))
        >>> is_within_dnd_window(datetime(2026, 7, 1, 23, 0), win)
        True
        >>> is_within_dnd_window(datetime(2026, 7, 1, 10, 0), win)
        False
    """
    if dnd_window is None:
        return False
    start, end = dnd_window
    t = dt.time()
    if start <= end:
        # Normal window: e.g. 08:00-20:00
        return start <= t <= end
    else:
        # Midnight-spanning window: e.g. 22:00-07:00
        return t >= start or t <= end


# ---------------------------------------------------------------------------
# Time / date helpers
# ---------------------------------------------------------------------------

def days_since(dt: Optional[datetime], reference: Optional[datetime] = None) -> Optional[float]:
    """Return the number of days between *dt* and *reference*.

    Args:
        dt:        The earlier timestamp (may be None).
        reference: The later timestamp.  Defaults to ``datetime.utcnow()``.

    Returns:
        Float number of days, or ``None`` if *dt* is ``None``.
    """
    if dt is None:
        return None
    ref = reference or datetime.utcnow()
    delta = ref - dt
    return delta.total_seconds() / 86_400.0


def recency_weight(days: Optional[float], half_life_days: float = 30.0) -> float:
    """Exponential decay weight based on age.

    Returns a value in (0, 1] where 1.0 means "today" and the value halves
    every *half_life_days* days.  Returns 0.0 for None input.

    Args:
        days:            Age in days (from :func:`days_since`).
        half_life_days:  Number of days for weight to halve.  Default 30.

    Returns:
        Float weight in [0.0, 1.0].
    """
    if days is None or days < 0:
        return 0.0
    import math
    return math.exp(-math.log(2) * days / half_life_days)


# ---------------------------------------------------------------------------
# String / text helpers
# ---------------------------------------------------------------------------

def normalize_text(text: Optional[str]) -> str:
    """Lowercase, collapse whitespace, strip.

    Args:
        text: Raw string or None.

    Returns:
        Cleaned string, or empty string for None/blank input.
    """
    if not text:
        return ""
    return " ".join(text.lower().split())


def truncate(text: str, max_chars: int = 200, suffix: str = "…") -> str:
    """Truncate *text* to *max_chars*, appending *suffix* if truncated.

    Args:
        text:      Input string.
        max_chars: Maximum character count before truncation.
        suffix:    String appended when truncation occurs.

    Returns:
        Possibly truncated string.
    """
    if len(text) <= max_chars:
        return text
    return text[: max_chars - len(suffix)] + suffix


# ---------------------------------------------------------------------------
# Safe numeric helpers
# ---------------------------------------------------------------------------

def safe_ratio(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Divide safely, returning *default* when denominator is zero.

    Args:
        numerator:   Dividend.
        denominator: Divisor.
        default:     Value returned when denominator == 0.

    Returns:
        numerator / denominator, or default.
    """
    if denominator == 0:
        return default
    return numerator / denominator


def clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    """Clamp *value* to the closed interval [lo, hi].

    Args:
        value: Input float.
        lo:    Lower bound (default 0.0).
        hi:    Upper bound (default 1.0).

    Returns:
        Value clamped to [lo, hi].
    """
    return max(lo, min(hi, value))
