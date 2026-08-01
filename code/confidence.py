"""
confidence.py
-------------
Multi-signal confidence calibration that replaces the raw LLM confidence.

Why not trust LLM confidence directly?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
LLMs are poorly calibrated — they return 0.95 for guesses and 0.95 for
near-certainties alike.  This module computes a calibrated score by combining:

  1. LLM raw confidence (anchors the estimate)
  2. Feature score alignment (do the signals agree with the action?)
  3. Evidence quality  (how many corroborating history records exist?)
  4. Safety signal boost (hard evidence like injection or reports)
  5. Cold-start penalty (no history → cap confidence)
  6. Notification load penalty (overloaded user → lower confidence in notify)

Calibration strategy
~~~~~~~~~~~~~~~~~~~~
We treat LLM confidence as a prior and update it with feature-derived
evidence using a soft Bayesian-style update:

    raw_adjusted = llm_conf * feature_alignment_weight
    boosted      = raw_adjusted + safety_boost + evidence_bonus
    penalised    = boosted - cold_start_penalty - load_penalty
    final        = clamp(penalised, floor, 1.0)

The floor is action-dependent:
  - mute  triggered by injection or reports: floor = 0.88
  - mute  otherwise: floor = 0.60
  - notify with high trust + urgency: floor = 0.70
  - digest: floor = 0.55

This produces a score distribution that matches the sample_messages.csv
examples (0.78–0.91 for clear cases, 0.60–0.69 for ambiguous ones).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from context_builder import EnrichedContext
from models import RoutingResult
from utils import clamp, safe_ratio

logger = logging.getLogger(__name__)

# Weights for feature alignment signal
_ALIGN_W = {
    "trust_notify":    0.30,   # trust_score contribution when action=notify
    "urgency_notify":  0.25,   # urgency_score when action=notify
    "risk_mute":       0.35,   # risk_score when action=mute
    "engagement_all":  0.15,   # engagement always contributes a little
}

# Maximum bonus/penalty magnitudes
_MAX_EVIDENCE_BONUS: float  = 0.12
_MAX_SAFETY_BOOST: float    = 0.15
_MAX_COLD_PENALTY: float    = 0.18
_MAX_LOAD_PENALTY: float    = 0.10

# Confidence floors by scenario
_FLOOR_INJECTION: float     = 0.92
_FLOOR_MUTE_RISK: float     = 0.68
_FLOOR_MUTE_DEFAULT: float  = 0.55
_FLOOR_NOTIFY_STRONG: float = 0.72
_FLOOR_NOTIFY_DEFAULT: float= 0.58
_FLOOR_DIGEST: float        = 0.52

# LLM anchor weight — how much raw LLM confidence contributes
_LLM_ANCHOR_WEIGHT: float   = 0.45


@dataclass(frozen=True)
class CalibrationDetail:
    """Breakdown of every component that contributed to the final confidence.

    Attributes:
        llm_raw:           Raw confidence from the LLM.
        feature_alignment: How well the feature scores support the action.
        evidence_bonus:    Bonus from corroborating history records.
        safety_boost:      Boost from hard safety signals (injection, reports).
        cold_start_penalty: Penalty for users with no history.
        load_penalty:      Penalty when user is notification-overloaded.
        floor_applied:     Minimum confidence floor for this scenario.
        final_confidence:  Resulting calibrated score.
    """

    llm_raw: float
    feature_alignment: float
    evidence_bonus: float
    safety_boost: float
    cold_start_penalty: float
    load_penalty: float
    floor_applied: float
    final_confidence: float

    def summary(self) -> str:
        return (
            f"llm={self.llm_raw:.2f} "
            f"align={self.feature_alignment:.2f} "
            f"ev_bonus={self.evidence_bonus:.2f} "
            f"safety={self.safety_boost:.2f} "
            f"cold_pen={self.cold_start_penalty:.2f} "
            f"load_pen={self.load_penalty:.2f} "
            f"floor={self.floor_applied:.2f} "
            f"→ {self.final_confidence:.3f}"
        )


class ConfidenceCalibrator:
    """Calibrates LLM confidence using feature signals and evidence quality.

    Stateless — instantiate once and reuse.
    """

    def calibrate(
        self,
        result: RoutingResult,
        enriched: EnrichedContext,
        evidence_count: int = 0,
    ) -> tuple[float, CalibrationDetail]:
        """Compute calibrated confidence for *result*.

        Args:
            result:         The routing decision from the Decision Engine.
            enriched:       The enriched context for this message.
            evidence_count: Number of evidence IDs selected by EvidenceSelector.

        Returns:
            (calibrated_confidence, CalibrationDetail)
        """
        feat   = enriched.features
        action = result.action

        llm_raw = clamp(result.confidence)

        # ── 1. Feature alignment ────────────────────────────────────────
        alignment = self._compute_alignment(action, feat)

        # ── 2. Evidence bonus ───────────────────────────────────────────
        ev_bonus = self._compute_evidence_bonus(evidence_count)

        # ── 3. Safety boost ─────────────────────────────────────────────
        safety_boost = self._compute_safety_boost(action, feat)

        # ── 4. Cold-start penalty ───────────────────────────────────────
        cold_pen = self._compute_cold_penalty(enriched)

        # ── 5. Notification load penalty ────────────────────────────────
        load_pen = self._compute_load_penalty(action, feat)

        # ── 6. Combine ──────────────────────────────────────────────────
        # LLM is an anchor; features provide the adjustment direction.
        raw = (
            llm_raw          * _LLM_ANCHOR_WEIGHT
            + alignment      * (1.0 - _LLM_ANCHOR_WEIGHT)
            + ev_bonus
            + safety_boost
            - cold_pen
            - load_pen
        )

        # ── 7. Apply floor ──────────────────────────────────────────────
        floor = self._compute_floor(action, feat)
        final = clamp(max(raw, floor))

        detail = CalibrationDetail(
            llm_raw=llm_raw,
            feature_alignment=alignment,
            evidence_bonus=ev_bonus,
            safety_boost=safety_boost,
            cold_start_penalty=cold_pen,
            load_penalty=load_pen,
            floor_applied=floor,
            final_confidence=final,
        )
        logger.debug(
            "[%s] Confidence calibration: %s",
            result.message_id, detail.summary(),
        )
        return final, detail

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_alignment(action: str, feat) -> float:
        """Score how well the feature scores support the chosen action.

        High trust + high urgency → supports notify.
        High risk                 → supports mute.
        Low engagement + moderate everything → supports digest.
        Misaligned signals        → lower alignment score.
        """
        if action == "notify":
            # Strong trust and urgency should both be present
            trust_part   = feat.trust_score   * _ALIGN_W["trust_notify"]
            urgency_part = feat.urgency_score  * _ALIGN_W["urgency_notify"]
            eng_part     = feat.engagement_score * _ALIGN_W["engagement_all"]
            # Risk penalises notify alignment
            risk_pen = feat.risk_score * 0.20
            return clamp(trust_part + urgency_part + eng_part - risk_pen)

        elif action == "mute":
            risk_part = feat.risk_score   * _ALIGN_W["risk_mute"]
            eng_part  = (1.0 - feat.engagement_score) * _ALIGN_W["engagement_all"]
            return clamp(risk_part + eng_part)

        else:  # digest
            # Digest is correct when neither notify nor mute signals are strong
            not_notify = 1.0 - max(feat.trust_score, feat.urgency_score) * 0.5
            not_mute   = 1.0 - feat.risk_score * 0.5
            return clamp((not_notify * 0.55 + not_mute * 0.45))

    @staticmethod
    def _compute_evidence_bonus(evidence_count: int) -> float:
        """Bonus for having corroborating historical evidence.

        0 evidence → 0.0
        1 evidence → 0.04
        2 evidence → 0.07
        3+ evidence → up to _MAX_EVIDENCE_BONUS
        """
        if evidence_count <= 0:
            return 0.0
        # Logarithmic scale — each additional piece matters less
        import math
        bonus = math.log2(evidence_count + 1) / math.log2(6) * _MAX_EVIDENCE_BONUS
        return clamp(bonus, 0.0, _MAX_EVIDENCE_BONUS)

    @staticmethod
    def _compute_safety_boost(action: str, feat) -> float:
        """Boost confidence when hard safety signals are present and action=mute."""
        if action != "mute":
            return 0.0
        boost = 0.0
        if feat.injection_detected:
            boost += 0.12
        if feat.risk.sender_report_history >= 0.90:
            boost += 0.06
        if feat.risk.business_risk >= 0.85:
            boost += 0.05
        return clamp(boost, 0.0, _MAX_SAFETY_BOOST)

    @staticmethod
    def _compute_cold_penalty(enriched: EnrichedContext) -> float:
        """Penalty when we have no behavioural history for this user.

        No history means we cannot distinguish legitimate senders from new
        scammers — confidence should reflect that uncertainty.
        """
        if enriched.retrieved.user.is_cold_start:
            return _MAX_COLD_PENALTY
        # Partial penalty when this specific sender has no history
        if not enriched.retrieved.history.has_history:
            return _MAX_COLD_PENALTY * 0.55
        return 0.0

    @staticmethod
    def _compute_load_penalty(action: str, feat) -> float:
        """Small penalty when action=notify but user is notification-overloaded.

        We are less certain the user wants to be interrupted when they are
        already receiving many notifications and dismissing most of them.
        """
        if action != "notify":
            return 0.0
        if feat.notification_pressure >= 0.70:
            return _MAX_LOAD_PENALTY
        if feat.notification_pressure >= 0.50:
            return _MAX_LOAD_PENALTY * 0.5
        return 0.0

    @staticmethod
    def _compute_floor(action: str, feat) -> float:
        """Minimum confidence floor for this action/signal combination."""
        if action == "mute":
            if feat.injection_detected or feat.risk.sender_report_history >= 0.90:
                return _FLOOR_INJECTION
            if feat.is_high_risk:
                return _FLOOR_MUTE_RISK
            return _FLOOR_MUTE_DEFAULT
        if action == "notify":
            if feat.is_trusted_sender and feat.is_high_urgency:
                return _FLOOR_NOTIFY_STRONG
            return _FLOOR_NOTIFY_DEFAULT
        return _FLOOR_DIGEST
