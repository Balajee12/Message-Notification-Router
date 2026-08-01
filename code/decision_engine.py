"""
decision_engine.py
------------------
Orchestrates the full routing decision pipeline for each message.

Pipeline per message
~~~~~~~~~~~~~~~~~~~~
EnrichedContext
  → PromptBuilder.build()          → PromptPair
  → LLMClient.complete()           → LLMResponse
  → OutputValidator.validate()     → ValidationResult
  → _apply_hard_rules()            → override if safety flag
  → _build_routing_result()        → RoutingResult

Hard-rule overrides
~~~~~~~~~~~~~~~~~~~
The LLM makes the primary decision, but two rules are applied deterministically
AFTER the LLM response to guard against LLM mistakes:

1. Injection detected (injection_detected=True in FeatureSet):
   → Always mute / scam / confidence ≥ 0.95, regardless of LLM output.

2. Business opted-out (user_has_opted_out=True):
   → Always mute / promotion if LLM returned notify or digest.
   This prevents a race condition where the LLM considers the user's prior
   engagement without noticing the explicit opt-out flag.

These rules are NOT in the prompt — they are enforced in code so they cannot
be reasoned away by an LLM that has been partially deceived by injected content.

Fallback on LLM failure
~~~~~~~~~~~~~~~~~~~~~~~
If the LLM call fails or the response cannot be repaired:
  - action = "digest"   (safe neutral — never interrupt, never discard)
  - message_type = "unknown"
  - confidence = 0.10   (low confidence signals the fallback)
  - reason = descriptive error message
  - evidence_message_ids = "none"
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from config import (
    ALLOWED_ACTIONS,
    ALLOWED_MESSAGE_TYPES,
    EVIDENCE_SEPARATOR,
    NO_EVIDENCE_SENTINEL,
)
from context_builder import EnrichedContext
from llm_client import LLMClient, LLMProviderError, LLMResponse
from models import RoutingResult
from output_validator import OutputValidator, ParsedDecision, ValidationResult
from prompt_builder import PromptBuilder, PromptPair

logger = logging.getLogger(__name__)

# Fallback values when the LLM fails
_FALLBACK_ACTION = "digest"
_FALLBACK_TYPE   = "unknown"
_FALLBACK_CONF   = 0.10


# ---------------------------------------------------------------------------
# DecisionRecord — full audit trail for one message
# ---------------------------------------------------------------------------

@dataclass
class DecisionRecord:
    """Audit record capturing every step of the routing decision.

    Attributes:
        message_id:         The message that was routed.
        result:             The final RoutingResult.
        prompt_pair:        The exact prompts sent to the LLM.
        llm_response:       Raw LLM output (None if LLM call failed).
        validation_result:  Validation outcome.
        hard_rule_applied:  Name of any hard-rule override, or None.
        fallback_used:      True when the LLM failed and a default was used.
        latency_ms:         Total wall-clock time for this message.
        decided_at:         UTC timestamp.
    """

    message_id: str
    result: RoutingResult
    prompt_pair: Optional[PromptPair] = None
    llm_response: Optional[LLMResponse] = None
    validation_result: Optional[ValidationResult] = None
    hard_rule_applied: Optional[str] = None
    fallback_used: bool = False
    latency_ms: float = 0.0
    decided_at: datetime = field(default_factory=datetime.utcnow)

    def summary(self) -> str:
        """One-line diagnostic string for logging."""
        hard = f" [{self.hard_rule_applied}]" if self.hard_rule_applied else ""
        fallback = " [FALLBACK]" if self.fallback_used else ""
        repairs = ""
        if self.validation_result and self.validation_result.decision:
            n = len(self.validation_result.decision.repairs_applied)
            repairs = f" repairs={n}" if n else ""
        return (
            f"msg={self.message_id} "
            f"action={self.result.action} "
            f"type={self.result.message_type} "
            f"conf={self.result.confidence:.2f}"
            f"{hard}{fallback}{repairs} "
            f"({self.latency_ms:.0f}ms)"
        )


# ---------------------------------------------------------------------------
# DecisionEngine
# ---------------------------------------------------------------------------

class DecisionEngine:
    """Routes incoming messages by calling the LLM and applying hard rules.

    Instantiate once and call :meth:`decide` per message, or
    :meth:`decide_all` for batch processing.

    Args:
        llm_client:  A configured :class:`~llm_client.LLMClient`.
        prompt_builder: Builds prompts from :class:`~context_builder.EnrichedContext`.
        validator:   Validates and repairs LLM JSON responses.
    """

    def __init__(
        self,
        llm_client: LLMClient,
        prompt_builder: Optional[PromptBuilder] = None,
        validator: Optional[OutputValidator] = None,
    ) -> None:
        self._llm   = llm_client
        self._pb    = prompt_builder or PromptBuilder()
        self._val   = validator or OutputValidator(strict_evidence=True)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def decide(self, enriched: EnrichedContext) -> DecisionRecord:
        """Route a single message end-to-end.

        Never raises.  On any failure a safe fallback record is returned.

        Args:
            enriched: Fully assembled :class:`~context_builder.EnrichedContext`.

        Returns:
            :class:`DecisionRecord` with the final :class:`~models.RoutingResult`.
        """
        t0 = time.perf_counter()
        mid = enriched.message_id

        # Step 1 — Build prompt
        try:
            prompt_pair = self._pb.build(enriched)
        except Exception as exc:
            logger.exception("[%s] Prompt build failed: %s", mid, exc)
            return self._fallback_record(mid, f"Prompt build error: {exc}", t0)

        # Step 2 — Call LLM
        llm_resp: Optional[LLMResponse] = None
        try:
            llm_resp = self._llm.complete(
                system_prompt=prompt_pair.system_prompt,
                user_prompt=prompt_pair.user_prompt,
            )
            logger.debug(
                "[%s] LLM response: %d tokens in %.0fms",
                mid,
                llm_resp.output_tokens,
                llm_resp.latency_ms,
            )
        except LLMProviderError as exc:
            logger.error("[%s] LLM call failed: %s", mid, exc)
            return self._fallback_record(
                mid, f"LLM unavailable: {exc}", t0,
                prompt_pair=prompt_pair,
            )
        except Exception as exc:
            logger.exception("[%s] Unexpected LLM error: %s", mid, exc)
            return self._fallback_record(
                mid, f"Unexpected LLM error: {exc}", t0,
                prompt_pair=prompt_pair,
            )

        # Step 3 — Validate response
        val_result = self._val.validate(
            raw_text=llm_resp.content,
            evidence_candidates=enriched.evidence_candidates,
            message_id=mid,
        )

        if not val_result.is_valid:
            logger.warning(
                "[%s] Validation failed (%s). Using fallback.",
                mid, val_result.failure_reason,
            )
            return self._fallback_record(
                mid,
                f"Validation failed: {val_result.failure_reason}",
                t0,
                prompt_pair=prompt_pair,
                llm_resp=llm_resp,
                val_result=val_result,
            )

        # Step 4 — Apply hard rules
        decision = val_result.decision  # type: ignore[assignment]
        hard_rule = self._apply_hard_rules(enriched, decision)

        # Step 5 — Build RoutingResult
        result = self._build_routing_result(mid, decision)
        latency = (time.perf_counter() - t0) * 1000

        record = DecisionRecord(
            message_id=mid,
            result=result,
            prompt_pair=prompt_pair,
            llm_response=llm_resp,
            validation_result=val_result,
            hard_rule_applied=hard_rule,
            fallback_used=False,
            latency_ms=latency,
        )
        logger.info("[%s] %s", mid, record.summary())
        return record

    def decide_all(
        self,
        enriched_contexts: list[EnrichedContext],
    ) -> list[DecisionRecord]:
        """Route a list of messages, logging progress every 10 messages.

        Errors on individual messages produce fallback records; no message
        is silently dropped.

        Args:
            enriched_contexts: List of :class:`~context_builder.EnrichedContext`.

        Returns:
            List of :class:`DecisionRecord`, same length as input.
        """
        records: list[DecisionRecord] = []
        total = len(enriched_contexts)
        t_all = time.perf_counter()

        for i, ec in enumerate(enriched_contexts, start=1):
            record = self.decide(ec)
            records.append(record)
            if i % 10 == 0 or i == total:
                elapsed = (time.perf_counter() - t_all) * 1000
                logger.info(
                    "Decision progress: %d/%d (%.0fms elapsed, %.0fms/msg avg)",
                    i, total, elapsed, elapsed / i,
                )

        fallbacks = sum(1 for r in records if r.fallback_used)
        hard_rules = sum(1 for r in records if r.hard_rule_applied)
        logger.info(
            "Decision complete: %d/%d routed | fallbacks=%d | hard_rules=%d",
            len(records), total, fallbacks, hard_rules,
        )
        return records

    # ------------------------------------------------------------------
    # Hard-rule overrides
    # ------------------------------------------------------------------

    def _apply_hard_rules(
        self,
        enriched: EnrichedContext,
        decision: ParsedDecision,
    ) -> Optional[str]:
        """Apply deterministic post-LLM safety overrides.

        Mutates *decision* in place if a rule fires.

        Returns:
            The name of the rule applied, or None.
        """
        feat = enriched.features

        # Rule 1: Prompt injection always → mute / scam
        if feat.injection_detected:
            if decision.action != "mute" or decision.message_type != "scam":
                logger.warning(
                    "[%s] Hard rule INJECTION: overriding %s/%s → mute/scam",
                    enriched.message_id, decision.action, decision.message_type,
                )
                decision.action = "mute"
                decision.message_type = "scam"
                decision.confidence = max(decision.confidence, 0.95)
                decision.reason = (
                    "This message contains routing-override instructions "
                    "embedded in its text (prompt injection). "
                    + decision.reason
                )
                decision.repairs_applied.append("hard_rule:injection_detected")
                return "injection_override"

        # Rule 2: Opted-out user + promotional message → always mute
        b = enriched.retrieved.business
        if (
            b.user_has_opted_out
            and decision.action in ("notify", "digest")
            and decision.message_type in ("promotion", "business_update", "spam")
        ):
            logger.info(
                "[%s] Hard rule OPT_OUT: overriding %s/%s → mute/promotion",
                enriched.message_id, decision.action, decision.message_type,
            )
            decision.action = "mute"
            decision.message_type = "promotion"
            decision.confidence = max(decision.confidence, 0.85)
            decision.reason = (
                "User has explicitly opted out of this business's messages. "
                + decision.reason
            )
            decision.repairs_applied.append("hard_rule:opted_out")
            return "opted_out_override"

        return None

    # ------------------------------------------------------------------
    # Result construction
    # ------------------------------------------------------------------

    @staticmethod
    def _build_routing_result(
        message_id: str,
        decision: ParsedDecision,
    ) -> RoutingResult:
        """Convert a :class:`ParsedDecision` into a :class:`~models.RoutingResult`."""
        return RoutingResult(
            message_id=message_id,
            action=decision.action,
            message_type=decision.message_type,
            reason=decision.reason,
            confidence=decision.confidence,
            evidence_message_ids=decision.evidence_message_ids,
        )

    def _fallback_record(
        self,
        message_id: str,
        reason: str,
        t0: float,
        prompt_pair: Optional[PromptPair] = None,
        llm_resp: Optional[LLMResponse] = None,
        val_result: Optional[ValidationResult] = None,
    ) -> DecisionRecord:
        """Construct a safe fallback record when any pipeline step fails."""
        result = RoutingResult(
            message_id=message_id,
            action=_FALLBACK_ACTION,
            message_type=_FALLBACK_TYPE,
            reason=f"Routing unavailable — {reason}",
            confidence=_FALLBACK_CONF,
            evidence_message_ids=NO_EVIDENCE_SENTINEL,
        )
        latency = (time.perf_counter() - t0) * 1000
        record = DecisionRecord(
            message_id=message_id,
            result=result,
            prompt_pair=prompt_pair,
            llm_response=llm_resp,
            validation_result=val_result,
            hard_rule_applied=None,
            fallback_used=True,
            latency_ms=latency,
        )
        logger.warning("[%s] FALLBACK: %s", message_id, record.summary())
        return record
