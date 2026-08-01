"""
output_validator.py
-------------------
Strict schema validation and graceful repair for LLM JSON responses.

Responsibility
~~~~~~~~~~~~~~
The LLM is instructed to return a single JSON object, but in practice it
may:
  - Wrap the JSON in markdown code fences (```json ... ```)
  - Add a sentence of preamble ("Sure, here is my decision: {...}")
  - Return a valid JSON value for action but with wrong casing ("Notify")
  - Return confidence outside [0, 1] (e.g. 95 instead of 0.95)
  - Include unknown evidence IDs not from the candidate list
  - Return an array instead of an object at the top level

This module handles all of these cases in a deterministic repair pipeline
before raising a hard validation error.  It never makes routing decisions —
if repair fails it returns a ValidationFailure that the engine converts to
a safe fallback RoutingResult.

Two-pass design
~~~~~~~~~~~~~~~
Pass 1 — Extraction: find valid JSON anywhere in the raw string.
Pass 2 — Repair: normalise field values, clamp numbers, filter bad IDs.
After both passes, validate the repaired dict against the strict schema.
If either pass fails, ValidationResult.is_valid == False.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Optional

from config import (
    ALLOWED_ACTIONS,
    ALLOWED_MESSAGE_TYPES,
    EVIDENCE_SEPARATOR,
    NO_EVIDENCE_SENTINEL,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------

@dataclass
class ParsedDecision:
    """A fully validated and repaired LLM routing decision.

    Attributes:
        action:               One of notify / digest / mute.
        message_type:         One of the 11 allowed types.
        reason:               Plain-English explanation (non-empty string).
        confidence:           Float in [0.0, 1.0].
        evidence_message_ids: Semicolon-separated valid IDs, or "none".
        repairs_applied:      List of repair operations that were applied.
    """

    action: str
    message_type: str
    reason: str
    confidence: float
    evidence_message_ids: str
    repairs_applied: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "message_type": self.message_type,
            "reason": self.reason,
            "confidence": self.confidence,
            "evidence_message_ids": self.evidence_message_ids,
        }


@dataclass
class ValidationResult:
    """Outcome of a validation attempt.

    Attributes:
        is_valid:  True when a usable ParsedDecision was produced.
        decision:  The validated decision (None if is_valid == False).
        errors:    List of unrecoverable validation errors.
        raw_text:  The original LLM response text (for debugging).
    """

    is_valid: bool
    decision: Optional[ParsedDecision]
    errors: list[str]
    raw_text: str

    @property
    def failure_reason(self) -> str:
        return "; ".join(self.errors) if self.errors else "unknown"


# ---------------------------------------------------------------------------
# Extraction helpers
# ---------------------------------------------------------------------------

# Matches a JSON object anywhere in the response, including after preamble
_JSON_OBJECT_RE = re.compile(r"\{[\s\S]*\}", re.DOTALL)


def _extract_json_object(text: str) -> Optional[dict[str, Any]]:
    """Extract the first JSON object from an arbitrary string.

    Handles:
      - Markdown code fences (```json ... ```)
      - Preamble text before the JSON
      - Trailing text after the JSON
      - Nested objects within the target object

    Args:
        text: Raw LLM response string.

    Returns:
        Parsed dict, or None if no valid JSON object is found.
    """
    if not text or not text.strip():
        return None

    # Strip markdown fences first
    clean = re.sub(r"```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    clean = clean.replace("```", "")

    # Try to find the outermost { ... } by scanning for balanced braces
    # json.loads on the first match handles most cases
    match = _JSON_OBJECT_RE.search(clean)
    if not match:
        return None

    # Walk from the match start to find the correctly balanced substring
    start = match.start()
    depth = 0
    for i, ch in enumerate(clean[start:], start=start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                candidate = clean[start : i + 1]
                try:
                    result = json.loads(candidate)
                    if isinstance(result, dict):
                        return result
                except json.JSONDecodeError:
                    pass
                break

    # Fallback: try json.loads on the full cleaned text
    try:
        result = json.loads(clean.strip())
        if isinstance(result, dict):
            return result
        # If it's a list, unwrap if single element
        if isinstance(result, list) and len(result) == 1 and isinstance(result[0], dict):
            return result[0]
    except json.JSONDecodeError:
        pass

    return None


# ---------------------------------------------------------------------------
# Repair functions
# ---------------------------------------------------------------------------

def _repair_action(raw: Any, repairs: list[str]) -> Optional[str]:
    """Normalise and validate the action field."""
    if not isinstance(raw, str):
        repairs.append(f"action: converted {type(raw).__name__!r} to str")
        raw = str(raw)
    normalised = raw.strip().lower()
    if normalised in ALLOWED_ACTIONS:
        if raw != normalised:
            repairs.append(f"action: normalised {raw!r} → {normalised!r}")
        return normalised
    # Fuzzy repair: find the closest allowed value
    for allowed in ALLOWED_ACTIONS:
        if allowed in normalised or normalised in allowed:
            repairs.append(f"action: fuzzy-repaired {raw!r} → {allowed!r}")
            return allowed
    return None


def _repair_message_type(raw: Any, repairs: list[str]) -> Optional[str]:
    """Normalise and validate the message_type field."""
    if not isinstance(raw, str):
        repairs.append(f"message_type: converted {type(raw).__name__!r} to str")
        raw = str(raw)
    normalised = raw.strip().lower().replace(" ", "_").replace("-", "_")
    if normalised in ALLOWED_MESSAGE_TYPES:
        if raw != normalised:
            repairs.append(f"message_type: normalised {raw!r} → {normalised!r}")
        return normalised
    for allowed in ALLOWED_MESSAGE_TYPES:
        if allowed in normalised or normalised in allowed:
            repairs.append(f"message_type: fuzzy-repaired {raw!r} → {allowed!r}")
            return allowed
    repairs.append(f"message_type: unknown value {raw!r}, defaulting to 'unknown'")
    return "unknown"


def _repair_confidence(raw: Any, repairs: list[str]) -> float:
    """Normalise and clamp the confidence field to [0.0, 1.0]."""
    try:
        value = float(raw)
    except (TypeError, ValueError):
        repairs.append(f"confidence: could not parse {raw!r}, defaulting to 0.5")
        return 0.5
    # Common mistake: model returns 85 instead of 0.85
    if value > 1.0:
        clamped = round(value / 100.0, 4) if value <= 100 else 1.0
        repairs.append(f"confidence: scaled {value} → {clamped}")
        value = clamped
    if value < 0.0:
        repairs.append(f"confidence: clamped {value} → 0.0")
        value = 0.0
    return round(min(max(value, 0.0), 1.0), 4)


def _repair_reason(raw: Any, repairs: list[str]) -> str:
    """Ensure reason is a non-empty string."""
    if not isinstance(raw, str) or not raw.strip():
        repairs.append("reason: empty or missing, using placeholder")
        return "Routing decision made based on available context signals."
    return raw.strip()


def _repair_evidence(
    raw: Any,
    valid_candidates: Optional[list[str]],
    repairs: list[str],
) -> str:
    """Validate and filter evidence_message_ids.

    Accepts:
      - A list of strings: ["message_0001", "message_0002"]
      - A single string: "message_0001;message_0002" or "none"
      - "none" sentinel

    Filters out any IDs not in valid_candidates (when provided).
    Returns semicolon-separated string or "none".
    """
    # Normalise to list
    if isinstance(raw, list):
        ids = [str(x).strip() for x in raw if x]
    elif isinstance(raw, str):
        raw_s = raw.strip()
        if raw_s.lower() in ("none", "", "[]", "null"):
            return NO_EVIDENCE_SENTINEL
        ids = [x.strip() for x in re.split(r"[;,\s]+", raw_s) if x.strip()]
    else:
        repairs.append(f"evidence_message_ids: unexpected type {type(raw).__name__}, using 'none'")
        return NO_EVIDENCE_SENTINEL

    # Filter sentinel
    ids = [i for i in ids if i.lower() != "none"]
    if not ids:
        return NO_EVIDENCE_SENTINEL

    # Filter against valid candidates if provided
    if valid_candidates:
        original_count = len(ids)
        ids = [i for i in ids if i in valid_candidates]
        removed = original_count - len(ids)
        if removed:
            repairs.append(
                f"evidence_message_ids: removed {removed} invalid ID(s) "
                "not in candidate list"
            )

    if not ids:
        return NO_EVIDENCE_SENTINEL

    return EVIDENCE_SEPARATOR.join(ids)


# ---------------------------------------------------------------------------
# OutputValidator — public interface
# ---------------------------------------------------------------------------

class OutputValidator:
    """Validates and repairs LLM JSON responses into :class:`ParsedDecision` objects.

    Stateless — instantiate once and reuse.

    Args:
        strict_evidence: When True, evidence IDs not in the provided
                         candidate list are removed.  When False, all
                         syntactically valid IDs are kept.  Default True.
    """

    def __init__(self, strict_evidence: bool = True) -> None:
        self._strict_evidence = strict_evidence

    def validate(
        self,
        raw_text: str,
        evidence_candidates: Optional[list[str]] = None,
        message_id: str = "",
    ) -> ValidationResult:
        """Parse, repair, and validate a raw LLM response string.

        Args:
            raw_text:           The raw string returned by the LLM.
            evidence_candidates: Valid evidence IDs for this message.
                                 Pass None to skip evidence filtering.
            message_id:         Used only for log messages.

        Returns:
            :class:`ValidationResult` with is_valid=True on success.
        """
        label = message_id or "unknown"
        errors: list[str] = []
        repairs: list[str] = []

        # --- Pass 1: Extract JSON object ---
        parsed = _extract_json_object(raw_text)
        if parsed is None:
            errors.append("No valid JSON object found in LLM response")
            logger.warning("[%s] JSON extraction failed. Raw: %r", label, raw_text[:200])
            return ValidationResult(
                is_valid=False, decision=None,
                errors=errors, raw_text=raw_text,
            )

        # --- Pass 2: Repair and validate each field ---

        # action
        action = _repair_action(parsed.get("action", ""), repairs)
        if action is None:
            errors.append(
                f"action field could not be repaired: "
                f"got {parsed.get('action')!r}"
            )

        # message_type
        message_type = _repair_message_type(
            parsed.get("message_type", "unknown"), repairs
        )

        # confidence
        confidence = _repair_confidence(parsed.get("confidence", 0.5), repairs)

        # reason
        reason = _repair_reason(parsed.get("reason", ""), repairs)

        # evidence_message_ids
        candidates = evidence_candidates if self._strict_evidence else None
        evidence = _repair_evidence(
            parsed.get("evidence_message_ids", "none"),
            candidates,
            repairs,
        )

        if errors:
            logger.warning(
                "[%s] Validation failed after repair: %s",
                label, "; ".join(errors),
            )
            return ValidationResult(
                is_valid=False, decision=None,
                errors=errors, raw_text=raw_text,
            )

        if repairs:
            logger.debug("[%s] Repairs applied: %s", label, "; ".join(repairs))

        decision = ParsedDecision(
            action=action,
            message_type=message_type,
            reason=reason,
            confidence=confidence,
            evidence_message_ids=evidence,
            repairs_applied=repairs,
        )
        return ValidationResult(
            is_valid=True,
            decision=decision,
            errors=[],
            raw_text=raw_text,
        )
