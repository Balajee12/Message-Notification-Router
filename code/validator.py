"""
validator.py
------------
Domain-level validation layer that sits above output_validator.py.

Separation of concerns
~~~~~~~~~~~~~~~~~~~~~~
output_validator.py  — repairs malformed LLM JSON (syntax, casing, types).
validator.py         — enforces domain business rules on the repaired values.

A ParsedDecision that passes output_validator is syntactically correct but
may still violate domain logic:
  - action="notify" for a message where injection_detected=True
  - action="notify" for a group the user has muted
  - evidence IDs that don't belong to this user's history
  - a reason that is shorter than one word or over 500 chars
  - action="mute" for the highest-urgency safety messages

This module catches those semantic violations and applies corrections or
flags them for the PostProcessor to handle.

Design
~~~~~~
ValidationIssue  — a single problem found (with severity and correction).
ValidationReport — all issues found for one prediction.
OutputValidator  — the stateless checker; returns a ValidationReport.

Severities:
  ERROR   — uncorrectable; the prediction must be replaced by a fallback.
  WARNING — auto-corrected in place; correction is noted in the report.
  INFO    — advisory only; no change made.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from config import (
    ALLOWED_ACTIONS,
    ALLOWED_MESSAGE_TYPES,
    EVIDENCE_SEPARATOR,
    NO_EVIDENCE_SENTINEL,
)
from context_builder import EnrichedContext
from models import RoutingResult

logger = logging.getLogger(__name__)

# Reason length bounds
_REASON_MIN_WORDS: int = 3
_REASON_MAX_CHARS: int = 500

# Evidence count limit in final output
_MAX_EVIDENCE_IDS: int = 5


# ---------------------------------------------------------------------------
# Severity
# ---------------------------------------------------------------------------

class Severity(str, Enum):
    ERROR   = "ERROR"
    WARNING = "WARNING"
    INFO    = "INFO"


# ---------------------------------------------------------------------------
# ValidationIssue
# ---------------------------------------------------------------------------

@dataclass
class ValidationIssue:
    """One problem found during domain validation.

    Attributes:
        severity:    ERROR / WARNING / INFO.
        field:       Which output field is affected.
        description: Human-readable description of the problem.
        correction:  Auto-applied correction (empty if none or ERROR).
    """

    severity: Severity
    field: str
    description: str
    correction: str = ""

    def __str__(self) -> str:
        corr = f" → {self.correction}" if self.correction else ""
        return f"[{self.severity.value}] {self.field}: {self.description}{corr}"


# ---------------------------------------------------------------------------
# ValidationReport
# ---------------------------------------------------------------------------

@dataclass
class ValidationReport:
    """All issues found for one prediction.

    Attributes:
        message_id:  Source message.
        issues:      All ValidationIssue objects found.
        result:      The (possibly corrected) RoutingResult after validation.
        is_valid:    True when no ERROR-severity issues remain.
    """

    message_id: str
    issues: list[ValidationIssue]
    result: RoutingResult
    is_valid: bool

    @property
    def has_errors(self) -> bool:
        return any(i.severity == Severity.ERROR for i in self.issues)

    @property
    def has_warnings(self) -> bool:
        return any(i.severity == Severity.WARNING for i in self.issues)

    def summary(self) -> str:
        errors   = sum(1 for i in self.issues if i.severity == Severity.ERROR)
        warnings = sum(1 for i in self.issues if i.severity == Severity.WARNING)
        return (
            f"msg={self.message_id} valid={self.is_valid} "
            f"errors={errors} warnings={warnings} "
            f"action={self.result.action} type={self.result.message_type}"
        )


# ---------------------------------------------------------------------------
# DomainValidator
# ---------------------------------------------------------------------------

class DomainValidator:
    """Applies domain business rules to a RoutingResult in the context of
    its source message.

    Stateless — instantiate once and reuse.

    Checks performed
    ~~~~~~~~~~~~~~~~
    1. action is in ALLOWED_ACTIONS                     → ERROR if not
    2. message_type is in ALLOWED_MESSAGE_TYPES         → WARNING → 'unknown'
    3. confidence in [0, 1]                             → WARNING → clamp
    4. reason length (min words, max chars)             → WARNING → truncate/pad
    5. evidence IDs exist in user history               → WARNING → strip invalid
    6. duplicate evidence IDs removed                   → INFO → deduplicate
    7. injection_detected → action must be mute/scam    → ERROR if not (uncorrectable;
       the decision_engine hard-rule should have caught this, but belt-and-suspenders)
    8. group muted by user → action must not be notify  → WARNING → downgrade to digest
    9. business opted out → action must not be notify   → WARNING → downgrade to mute
    10. evidence IDs capped at _MAX_EVIDENCE_IDS        → INFO → trim
    """

    def validate(
        self,
        result: RoutingResult,
        enriched: EnrichedContext,
        valid_history_ids: Optional[set[str]] = None,
    ) -> ValidationReport:
        """Validate and auto-correct *result* against domain rules.

        Args:
            result:            The RoutingResult from the Decision Engine.
            enriched:          The EnrichedContext for this message.
            valid_history_ids: Set of valid history message IDs for this user.
                               Pass None to skip history ID validation.

        Returns:
            :class:`ValidationReport` with corrected result and issue list.
        """
        issues: list[ValidationIssue] = []

        # Work on a mutable copy so we can correct in place
        action       = result.action
        message_type = result.message_type
        reason       = result.reason
        confidence   = result.confidence
        evidence_str = result.evidence_message_ids

        feat = enriched.features
        b    = enriched.retrieved.business
        g    = enriched.retrieved.group

        # ── Check 1: action enum ────────────────────────────────────────
        if action not in ALLOWED_ACTIONS:
            issues.append(ValidationIssue(
                Severity.ERROR, "action",
                f"Invalid action value: {action!r}. "
                "No auto-correction possible.",
            ))
            # Downstream will use fallback — stop further checks
            return ValidationReport(
                message_id=result.message_id,
                issues=issues,
                result=result,
                is_valid=False,
            )

        # ── Check 2: message_type enum ──────────────────────────────────
        if message_type not in ALLOWED_MESSAGE_TYPES:
            old = message_type
            message_type = "unknown"
            issues.append(ValidationIssue(
                Severity.WARNING, "message_type",
                f"Invalid value {old!r}.",
                correction="unknown",
            ))

        # ── Check 3: confidence range ───────────────────────────────────
        if not (0.0 <= confidence <= 1.0):
            old_c = confidence
            confidence = max(0.0, min(1.0, confidence))
            issues.append(ValidationIssue(
                Severity.WARNING, "confidence",
                f"Out of range: {old_c}.",
                correction=str(round(confidence, 4)),
            ))

        # ── Check 4: reason quality ─────────────────────────────────────
        reason_words = len(reason.split())
        if reason_words < _REASON_MIN_WORDS:
            old_r = reason
            reason = f"Routing decision: {action} based on available context."
            issues.append(ValidationIssue(
                Severity.WARNING, "reason",
                f"Too short ({reason_words} words).",
                correction=reason,
            ))
        elif len(reason) > _REASON_MAX_CHARS:
            reason = reason[:_REASON_MAX_CHARS - 1] + "…"
            issues.append(ValidationIssue(
                Severity.WARNING, "reason",
                f"Too long (>{_REASON_MAX_CHARS} chars), truncated.",
                correction=f"{len(reason)} chars",
            ))

        # ── Check 5 & 6: evidence ID validation and deduplication ───────
        evidence_str, ev_issues = self._validate_evidence(
            evidence_str, valid_history_ids
        )
        issues.extend(ev_issues)

        # ── Check 7: injection detected must be mute/scam ───────────────
        if feat.injection_detected and action != "mute":
            issues.append(ValidationIssue(
                Severity.ERROR, "action",
                "injection_detected=True but action is not mute. "
                "Decision Engine hard rule should have caught this.",
            ))
            return ValidationReport(
                message_id=result.message_id,
                issues=issues,
                result=result,
                is_valid=False,
            )

        # ── Check 8: muted group must not notify ────────────────────────
        if g.group_muted_by_user and action == "notify":
            action = "digest"
            issues.append(ValidationIssue(
                Severity.WARNING, "action",
                "User has muted this group; downgrading notify → digest.",
                correction="digest",
            ))

        # ── Check 9: opted-out business must not notify ─────────────────
        if b.user_has_opted_out and action in ("notify", "digest"):
            if message_type in ("promotion", "business_update", "unknown"):
                action = "mute"
                issues.append(ValidationIssue(
                    Severity.WARNING, "action",
                    "User opted out; overriding to mute.",
                    correction="mute",
                ))

        # ── Build corrected result ───────────────────────────────────────
        corrected = RoutingResult(
            message_id=result.message_id,
            action=action,
            message_type=message_type,
            reason=reason,
            confidence=round(confidence, 4),
            evidence_message_ids=evidence_str,
        )

        if issues:
            logger.debug(
                "[%s] Validation issues: %s",
                result.message_id,
                " | ".join(str(i) for i in issues),
            )

        return ValidationReport(
            message_id=result.message_id,
            issues=issues,
            result=corrected,
            is_valid=not any(i.severity == Severity.ERROR for i in issues),
        )

    @staticmethod
    def _validate_evidence(
        evidence_str: str,
        valid_ids: Optional[set[str]],
    ) -> tuple[str, list[ValidationIssue]]:
        """Validate, deduplicate, and cap the evidence ID string.

        Returns:
            (cleaned_evidence_str, list_of_issues)
        """
        issues: list[ValidationIssue] = []

        if evidence_str.strip().lower() in (NO_EVIDENCE_SENTINEL, "", "[]"):
            return NO_EVIDENCE_SENTINEL, issues

        raw_ids = [
            eid.strip()
            for eid in evidence_str.split(EVIDENCE_SEPARATOR)
            if eid.strip() and eid.strip().lower() != NO_EVIDENCE_SENTINEL
        ]

        # Deduplicate preserving order
        seen: set[str] = set()
        unique_ids: list[str] = []
        for eid in raw_ids:
            if eid not in seen:
                seen.add(eid)
                unique_ids.append(eid)

        if len(unique_ids) < len(raw_ids):
            issues.append(ValidationIssue(
                Severity.INFO, "evidence_message_ids",
                f"Removed {len(raw_ids) - len(unique_ids)} duplicate ID(s).",
            ))

        # Filter against valid history IDs
        if valid_ids is not None:
            before = len(unique_ids)
            unique_ids = [eid for eid in unique_ids if eid in valid_ids]
            removed = before - len(unique_ids)
            if removed:
                issues.append(ValidationIssue(
                    Severity.WARNING, "evidence_message_ids",
                    f"Removed {removed} ID(s) not found in user history.",
                ))

        # Cap length
        if len(unique_ids) > _MAX_EVIDENCE_IDS:
            unique_ids = unique_ids[:_MAX_EVIDENCE_IDS]
            issues.append(ValidationIssue(
                Severity.INFO, "evidence_message_ids",
                f"Trimmed to {_MAX_EVIDENCE_IDS} IDs.",
            ))

        if not unique_ids:
            return NO_EVIDENCE_SENTINEL, issues

        return EVIDENCE_SEPARATOR.join(unique_ids), issues
