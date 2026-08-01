"""
postprocessor.py
----------------
Orchestrates the full post-processing pipeline after the Decision Engine.

Pipeline
~~~~~~~~
DecisionRecord
  ──▶  EvidenceSelector.select()        → final evidence IDs + scored list
  ──▶  DomainValidator.validate()       → ValidationReport (corrected result)
  ──▶  ConfidenceCalibrator.calibrate() → calibrated confidence + detail
  ──▶  FinalPrediction                  → output-ready row

Order matters
~~~~~~~~~~~~~
1. Evidence selection comes first because the calibrator uses evidence_count
   to compute the evidence bonus, and the validator needs the final evidence
   string to check ID validity.

2. Validation comes second because it corrects action/type/reason fields
   that the calibrator will reference.

3. Calibration comes last so it sees the corrected action (not the raw LLM
   action) when computing feature alignment.

FinalPrediction
~~~~~~~~~~~~~~~
The sole output of this pipeline.  Maps directly to one output.csv row.
It carries all intermediate artefacts (validation report, calibration detail,
scored evidence) for debugging and for the evaluation script.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from config import (
    NO_EVIDENCE_SENTINEL,
    OUTPUT_COLUMNS,
    EVIDENCE_SEPARATOR,
)
from confidence import CalibrationDetail, ConfidenceCalibrator
from context_builder import EnrichedContext
from decision_engine import DecisionRecord
from evidence_selector import EvidenceSelector, ScoredEvidence
from models import RoutingResult
from validator import DomainValidator, ValidationReport

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# FinalPrediction
# ---------------------------------------------------------------------------

@dataclass
class FinalPrediction:
    """One output-ready row plus full post-processing audit trail.

    Attributes:
        message_id:            Incoming message ID.
        action:                Final routing action.
        message_type:          Final message type.
        reason:                Human-readable reason.
        confidence:            Calibrated confidence score.
        evidence_message_ids:  Semicolon-separated evidence IDs or "none".

        validation_report:     Full ValidationReport (issues and corrections).
        calibration_detail:    CalibrationDetail breakdown.
        scored_evidence:       All ScoredEvidence objects before top-N cap.
        fallback_used:         True when decision engine used a fallback.
        produced_at:           UTC timestamp.
    """

    message_id: str
    action: str
    message_type: str
    reason: str
    confidence: float
    evidence_message_ids: str

    validation_report: Optional[ValidationReport] = None
    calibration_detail: Optional[CalibrationDetail] = None
    scored_evidence: list[ScoredEvidence] = field(default_factory=list)
    fallback_used: bool = False
    produced_at: datetime = field(default_factory=datetime.utcnow)

    def to_output_row(self) -> dict[str, object]:
        """Return a dict matching the required output.csv column order."""
        return {
            "message_id":           self.message_id,
            "action":               self.action,
            "message_type":         self.message_type,
            "reason":               self.reason,
            "confidence":           round(self.confidence, 4),
            "evidence_message_ids": self.evidence_message_ids,
        }

    def summary(self) -> str:
        """One-line diagnostic string for logging."""
        issues = len(self.validation_report.issues) if self.validation_report else 0
        calib  = (
            f"conf_delta={self.confidence - self.calibration_detail.llm_raw:+.2f}"
            if self.calibration_detail else ""
        )
        ev_count = (
            0 if self.evidence_message_ids == NO_EVIDENCE_SENTINEL
            else len(self.evidence_message_ids.split(EVIDENCE_SEPARATOR))
        )
        return (
            f"msg={self.message_id} "
            f"action={self.action} type={self.message_type} "
            f"conf={self.confidence:.3f} {calib} "
            f"evidence={ev_count} issues={issues}"
            + (" [FALLBACK]" if self.fallback_used else "")
        )


# ---------------------------------------------------------------------------
# PostProcessor
# ---------------------------------------------------------------------------

class PostProcessor:
    """Orchestrates evidence selection, validation, and confidence calibration.

    Instantiate once and call :meth:`process` per decision record, or
    :meth:`process_all` for batch processing.

    Args:
        evidence_selector:    Override the default :class:`~evidence_selector.EvidenceSelector`.
        domain_validator:     Override the default :class:`~validator.DomainValidator`.
        confidence_calibrator: Override the default :class:`~confidence.ConfidenceCalibrator`.
        valid_history_ids:    Pre-built set of all history message IDs for
                              evidence ID validation.  Build once and reuse.
    """

    def __init__(
        self,
        evidence_selector: Optional[EvidenceSelector] = None,
        domain_validator: Optional[DomainValidator] = None,
        confidence_calibrator: Optional[ConfidenceCalibrator] = None,
        valid_history_ids: Optional[set[str]] = None,
    ) -> None:
        self._ev_sel  = evidence_selector  or EvidenceSelector()
        self._val     = domain_validator   or DomainValidator()
        self._cal     = confidence_calibrator or ConfidenceCalibrator()
        self._hist_ids = valid_history_ids  # may be None → skip history ID check

    @classmethod
    def from_bundle(cls, bundle) -> "PostProcessor":
        """Convenience factory: build a PostProcessor from a DatasetBundle.

        Extracts all valid history message IDs so the validator can check
        that evidence IDs are real.

        Args:
            bundle: A fully loaded :class:`~data_loader.DatasetBundle`.

        Returns:
            Ready :class:`PostProcessor`.
        """
        valid_ids = set(bundle.message_history_df["message_id"].tolist())
        logger.info(
            "PostProcessor built with %d valid history IDs.", len(valid_ids)
        )
        return cls(valid_history_ids=valid_ids)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process(
        self,
        record: DecisionRecord,
        enriched: EnrichedContext,
    ) -> FinalPrediction:
        """Post-process one decision record into a FinalPrediction.

        Args:
            record:   Output of :class:`~decision_engine.DecisionEngine.decide`.
            enriched: The :class:`~context_builder.EnrichedContext` for this message.

        Returns:
            :class:`FinalPrediction` ready to be written to output.csv.
        """
        mid = record.message_id

        # Step 1 — Evidence selection
        evidence_str, scored_evidence = self._ev_sel.select(record.result, enriched)
        evidence_count = (
            0 if evidence_str == NO_EVIDENCE_SENTINEL
            else len(evidence_str.split(EVIDENCE_SEPARATOR))
        )

        # Inject the selected evidence into a working copy of the result
        working_result = RoutingResult(
            message_id=record.result.message_id,
            action=record.result.action,
            message_type=record.result.message_type,
            reason=record.result.reason,
            confidence=record.result.confidence,
            evidence_message_ids=evidence_str,
        )

        # Step 2 — Domain validation (may correct action/type/reason/evidence)
        val_report = self._val.validate(
            result=working_result,
            enriched=enriched,
            valid_history_ids=self._hist_ids,
        )

        if not val_report.is_valid:
            # Uncorrectable error — produce a safe fallback prediction
            logger.warning(
                "[%s] Validation produced uncorrectable errors: %s",
                mid, val_report.summary(),
            )
            return self._fallback_prediction(
                mid, val_report, scored_evidence, record.fallback_used
            )

        validated_result = val_report.result

        # Step 3 — Confidence calibration (uses corrected action + evidence count)
        calibrated_conf, cal_detail = self._cal.calibrate(
            result=validated_result,
            enriched=enriched,
            evidence_count=evidence_count,
        )

        prediction = FinalPrediction(
            message_id=mid,
            action=validated_result.action,
            message_type=validated_result.message_type,
            reason=validated_result.reason,
            confidence=calibrated_conf,
            evidence_message_ids=validated_result.evidence_message_ids,
            validation_report=val_report,
            calibration_detail=cal_detail,
            scored_evidence=scored_evidence,
            fallback_used=record.fallback_used,
        )
        logger.debug("[%s] PostProcessor: %s", mid, prediction.summary())
        return prediction

    def process_all(
        self,
        records: list[DecisionRecord],
        enriched_contexts: list[EnrichedContext],
    ) -> list[FinalPrediction]:
        """Post-process a list of decision records.

        Errors on individual messages are caught and produce fallback
        predictions — no message is silently dropped.

        Args:
            records:           Decision records from the engine.
            enriched_contexts: Corresponding enriched contexts (same order).

        Returns:
            List of :class:`FinalPrediction`, same length as inputs.
        """
        if len(records) != len(enriched_contexts):
            raise ValueError(
                f"records ({len(records)}) and enriched_contexts "
                f"({len(enriched_contexts)}) must have the same length."
            )

        predictions: list[FinalPrediction] = []
        total = len(records)
        action_counts: dict[str, int] = {}

        for i, (rec, ec) in enumerate(zip(records, enriched_contexts), start=1):
            try:
                pred = self.process(rec, ec)
            except Exception as exc:
                logger.exception(
                    "[%s] PostProcessor error (message %d/%d): %s",
                    rec.message_id, i, total, exc,
                )
                pred = self._fallback_prediction(
                    rec.message_id, None, [], True
                )
            predictions.append(pred)
            action_counts[pred.action] = action_counts.get(pred.action, 0) + 1

        # Summary statistics
        avg_conf = (
            sum(p.confidence for p in predictions) / len(predictions)
            if predictions else 0.0
        )
        with_evidence = sum(
            1 for p in predictions
            if p.evidence_message_ids != NO_EVIDENCE_SENTINEL
        )
        val_issues = sum(
            len(p.validation_report.issues)
            for p in predictions
            if p.validation_report
        )

        logger.info(
            "PostProcessor complete: %d predictions | "
            "notify=%d digest=%d mute=%d | "
            "avg_conf=%.3f | with_evidence=%d | val_issues=%d",
            len(predictions),
            action_counts.get("notify", 0),
            action_counts.get("digest", 0),
            action_counts.get("mute",   0),
            avg_conf,
            with_evidence,
            val_issues,
        )
        return predictions

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _fallback_prediction(
        message_id: str,
        val_report: Optional[ValidationReport],
        scored_evidence: list[ScoredEvidence],
        fallback_used: bool,
    ) -> FinalPrediction:
        """Safe fallback when validation produces an unrecoverable error."""
        return FinalPrediction(
            message_id=message_id,
            action="digest",
            message_type="unknown",
            reason="Post-processing encountered an error; using safe fallback.",
            confidence=0.10,
            evidence_message_ids=NO_EVIDENCE_SENTINEL,
            validation_report=val_report,
            calibration_detail=None,
            scored_evidence=scored_evidence,
            fallback_used=True,
        )
