"""
feature_engineering.py
-----------------------
Orchestrates all scoring primitives into a single, structured FeatureSet.

Responsibility
~~~~~~~~~~~~~~
The FeatureEngineer takes a fully assembled MessageContext (from retrieval.py)
and calls the atomic primitives in scoring.py to produce five composite
scores plus a rich bag of boolean/float raw signals.  It does NOT make
routing decisions — it summarises context into signals.

Architecture
~~~~~~~~~~~~
MessageContext  ──▶  FeatureEngineer.engineer()  ──▶  FeatureSet

The FeatureSet is the sole input to the Decision Engine (router).  Every
signal that the LLM prompt will reference comes from here — not from the
raw MessageContext — so prompt construction is predictable and testable.

Score definitions
~~~~~~~~~~~~~~~~~
trust_score            [0, 1]  How trustworthy is the sender for this user?
urgency_score          [0, 1]  How time-sensitive is this message?
risk_score             [0, 1]  How likely is this to be spam/scam/harmful?
engagement_score       [0, 1]  How engaged is this user with this sender?
notification_pressure  [0, 1]  How loaded is this user's notification queue?

All five scores are deliberately independent.  A message can be both high
trust AND high risk (e.g. a real bank's domain being spoofed) — the router
must reason about the combination, not collapse it to a single number here.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from statistics import mean
from typing import Optional

from retrieval import MessageContext
from scoring import (
    score_business_category_urgency,
    score_business_risk,
    score_business_trust,
    score_direct_mention,
    score_dismissal_engagement,
    score_forwarded_count_urgency,
    score_forwarded_risk,
    score_group_sender_trust,
    score_group_type_urgency,
    score_notification_pressure,
    score_open_engagement,
    score_prompt_injection,
    score_quiet_hours,
    score_reaction_speed,
    score_repeated_unwanted,
    score_scam_keywords,
    score_sender_familiarity,
    score_sender_report_history,
    score_text_urgency,
    score_unknown_sender,
    score_user_relationship,
    score_weighted_engagement,
)
from utils import clamp, safe_ratio

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# TrustFeatures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TrustFeatures:
    """All raw trust signals before aggregation.

    Attributes:
        sender_familiarity:       How well the user knows this sender [0,1].
        business_trust:           Verified/domain/age/report score [0,1].
        user_relationship:        Depth of user-business relationship [0,1].
        group_sender_trust:       Admin-role bonus in operational groups [0,1].
        weighted_engagement:      Recency-weighted engagement history [0,1].
        trust_score:              Composite trust score [0,1].
    """

    sender_familiarity: float
    business_trust: float
    user_relationship: float
    group_sender_trust: float
    weighted_engagement: float
    trust_score: float


# ---------------------------------------------------------------------------
# UrgencyFeatures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class UrgencyFeatures:
    """All raw urgency signals before aggregation.

    Attributes:
        text_urgency:             Keyword-based urgency score [0,1].
        direct_mention:           User is @mentioned [0,1].
        group_type_urgency:       Baseline urgency from group type [0,1].
        business_category_urgency: Baseline urgency from business category [0,1].
        forward_penalty:          Reduction for high forwarded_count [0,1].
        urgency_score:            Composite urgency score [0,1].
    """

    text_urgency: float
    direct_mention: float
    group_type_urgency: float
    business_category_urgency: float
    forward_penalty: float
    urgency_score: float


# ---------------------------------------------------------------------------
# RiskFeatures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RiskFeatures:
    """All raw risk signals before aggregation.

    Attributes:
        scam_keywords:            Scam keyword density in text [0,1].
        prompt_injection:         Instruction-injection detected [0,1].
        business_risk:            Business verification/domain risk [0,1].
        forwarded_risk:           Risk from high forwarding count [0,1].
        sender_report_history:    User's own prior reports of sender [0,1].
        repeated_unwanted:        Dismiss/mute pattern from this sender [0,1].
        unknown_sender:           Risk from a completely new sender [0,1].
        injection_detected:       Hard bool: any injection pattern matched.
        risk_score:               Composite risk score [0,1].
    """

    scam_keywords: float
    prompt_injection: float
    business_risk: float
    forwarded_risk: float
    sender_report_history: float
    repeated_unwanted: float
    unknown_sender: float
    injection_detected: bool
    risk_score: float


# ---------------------------------------------------------------------------
# EngagementFeatures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EngagementFeatures:
    """All raw engagement signals before aggregation.

    Attributes:
        open_engagement:    Open + reply rate combined [0,1].
        dismiss_penalty:    Inverse engagement from high dismissal [0,1].
        reaction_speed:     How quickly user reacts to this sender [0,1].
        engagement_score:   Composite engagement score [0,1].
    """

    open_engagement: float
    dismiss_penalty: float
    reaction_speed: Optional[float]
    engagement_score: float


# ---------------------------------------------------------------------------
# NotificationLoadFeatures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class NotificationLoadFeatures:
    """All raw notification load signals before aggregation.

    Attributes:
        quiet_hours_penalty:      Heavy penalty when in DND window [0,1].
        volume_and_dismiss_pressure: Volume × dismissal rate pressure [0,1].
        notification_pressure:    Composite notification pressure score [0,1].
        is_overloaded:            Hard bool: user is notification-fatigued.
        is_in_dnd:                Message arrived during quiet hours.
    """

    quiet_hours_penalty: float
    volume_and_dismiss_pressure: float
    notification_pressure: float
    is_overloaded: bool
    is_in_dnd: bool


# ---------------------------------------------------------------------------
# FeatureSet — the root output object
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FeatureSet:
    """Complete, structured feature snapshot for a single message.

    This is the sole input to the Decision Engine and the ContextBuilder.
    Every field is deterministic given the same MessageContext input.

    Attributes:
        message_id:           Echoes the input message ID.
        user_id:              Receiving user ID.
        conversation_type:    ``personal``, ``group``, or ``business``.
        message_text_preview: First 200 chars of message text (for prompts).
        has_media:            Whether there is an image or voice attachment.
        media_type:           ``image``, ``voice``, or empty.
        forwarded_count:      Raw forwarded count from the message.

        trust:                Detailed trust feature breakdown.
        urgency:              Detailed urgency feature breakdown.
        risk:                 Detailed risk feature breakdown.
        engagement:           Detailed engagement feature breakdown.
        load:                 Detailed notification load feature breakdown.

        trust_score:          Top-level trust score [0,1].
        urgency_score:        Top-level urgency score [0,1].
        risk_score:           Top-level risk score [0,1].
        engagement_score:     Top-level engagement score [0,1].
        notification_pressure: Top-level notification pressure [0,1].

        injection_detected:   Hard safety flag — prompt injection found.
        is_high_risk:         True when risk_score >= 0.65.
        is_high_urgency:      True when urgency_score >= 0.60.
        is_trusted_sender:    True when trust_score >= 0.60.
        is_overloaded_user:   True when notification_pressure >= 0.65.

        engineered_at:        UTC timestamp of feature engineering.
    """

    message_id: str
    user_id: str
    conversation_type: str
    message_text_preview: str
    has_media: bool
    media_type: str
    forwarded_count: int

    trust: TrustFeatures
    urgency: UrgencyFeatures
    risk: RiskFeatures
    engagement: EngagementFeatures
    load: NotificationLoadFeatures

    # Top-level composite scores (mirrors from sub-features for convenience)
    trust_score: float
    urgency_score: float
    risk_score: float
    engagement_score: float
    notification_pressure: float

    # Hard flags derived from scores
    injection_detected: bool
    is_high_risk: bool
    is_high_urgency: bool
    is_trusted_sender: bool
    is_overloaded_user: bool

    engineered_at: datetime = field(default_factory=datetime.utcnow)

    def score_summary(self) -> str:
        """Return a compact diagnostic string for logging."""
        return (
            f"msg={self.message_id} "
            f"T={self.trust_score:.2f} "
            f"U={self.urgency_score:.2f} "
            f"R={self.risk_score:.2f} "
            f"E={self.engagement_score:.2f} "
            f"P={self.notification_pressure:.2f} "
            f"inject={self.injection_detected} "
            f"high_risk={self.is_high_risk}"
        )


# ---------------------------------------------------------------------------
# FeatureEngineer
# ---------------------------------------------------------------------------

class FeatureEngineer:
    """Transforms a :class:`~retrieval.MessageContext` into a :class:`FeatureSet`.

    Stateless — instantiate once and call :meth:`engineer` per message.
    All weighting constants are class-level so they are easy to tune without
    touching the scoring primitives.

    Composite score formulas
    ~~~~~~~~~~~~~~~~~~~~~~~~
    trust_score = (
        sender_familiarity      * 0.25 +
        business_trust          * 0.25 +
        user_relationship       * 0.20 +
        group_sender_trust      * 0.15 +
        weighted_engagement     * 0.15
    )

    urgency_score = (
        text_urgency            * 0.35 +
        direct_mention          * 0.25 +
        context_urgency         * 0.25 +  # group_type or business_category
        (1 - forward_penalty)   * 0.15
    )  clamped to [0, 1]

    risk_score = max(
        prompt_injection,           # hard override — one signal dominates
        scam_keywords * 0.20 +
        business_risk * 0.25 +
        forwarded_risk * 0.15 +
        sender_report_history * 0.20 +
        repeated_unwanted * 0.10 +
        unknown_sender * 0.10
    )

    engagement_score = (
        open_engagement         * 0.55 +
        (1 - dismiss_penalty)   * 0.30 +
        reaction_speed          * 0.15
    )

    notification_pressure = (
        quiet_hours_penalty     * 0.35 +
        volume_and_dismiss      * 0.65
    )
    """

    # Composite weight constants — centralised for easy tuning
    _TRUST_W = dict(
        sender_familiarity=0.25,
        business_trust=0.25,
        user_relationship=0.20,
        group_sender_trust=0.15,
        weighted_engagement=0.15,
    )
    _URGENCY_W = dict(
        text=0.35,
        mention=0.25,
        context=0.25,
        forward_factor=0.15,
    )
    _RISK_W = dict(
        scam_keywords=0.20,
        business_risk=0.25,
        forwarded_risk=0.15,
        sender_report=0.20,
        repeated_unwanted=0.10,
        unknown_sender=0.10,
    )
    _ENGAGEMENT_W = dict(
        open_engagement=0.55,
        dismiss_complement=0.30,
        reaction_speed=0.15,
    )
    _LOAD_W = dict(
        quiet_hours=0.35,
        volume_dismiss=0.65,
    )

    # Decision thresholds
    _RISK_HIGH_THRESHOLD: float = 0.65
    _URGENCY_HIGH_THRESHOLD: float = 0.60
    _TRUST_HIGH_THRESHOLD: float = 0.60
    _PRESSURE_HIGH_THRESHOLD: float = 0.65
    _INJECTION_THRESHOLD: float = 0.90

    def engineer(self, ctx: MessageContext) -> FeatureSet:
        """Compute and return a :class:`FeatureSet` for *ctx*.

        Args:
            ctx: Fully assembled :class:`~retrieval.MessageContext`.

        Returns:
            A populated :class:`FeatureSet`.

        Raises:
            Exception: Propagates any unexpected error after logging it.
        """
        try:
            trust   = self._compute_trust(ctx)
            urgency = self._compute_urgency(ctx)
            risk    = self._compute_risk(ctx)
            eng     = self._compute_engagement(ctx)
            load    = self._compute_load(ctx)

            from utils import truncate
            fs = FeatureSet(
                message_id=ctx.message.message_id,
                user_id=ctx.message.user_id,
                conversation_type=ctx.message.conversation_type,
                message_text_preview=truncate(ctx.message.message_text, 200),
                has_media=ctx.media.has_media,
                media_type=ctx.media.media_type,
                forwarded_count=ctx.message.forwarded_count,

                trust=trust,
                urgency=urgency,
                risk=risk,
                engagement=eng,
                load=load,

                trust_score=trust.trust_score,
                urgency_score=urgency.urgency_score,
                risk_score=risk.risk_score,
                engagement_score=eng.engagement_score,
                notification_pressure=load.notification_pressure,

                injection_detected=risk.injection_detected,
                is_high_risk=risk.risk_score >= self._RISK_HIGH_THRESHOLD,
                is_high_urgency=urgency.urgency_score >= self._URGENCY_HIGH_THRESHOLD,
                is_trusted_sender=trust.trust_score >= self._TRUST_HIGH_THRESHOLD,
                is_overloaded_user=load.notification_pressure >= self._PRESSURE_HIGH_THRESHOLD,
            )
            logger.debug("FeatureSet: %s", fs.score_summary())
            return fs

        except Exception:
            logger.exception(
                "FeatureEngineer failed for message_id=%s", ctx.message.message_id
            )
            raise

    def engineer_all(self, contexts: list[MessageContext]) -> list[FeatureSet]:
        """Engineer features for a list of contexts, logging progress.

        Errors on individual messages are caught and logged; that message
        is skipped.  The caller should check len(result) == len(contexts).

        Args:
            contexts: List of :class:`~retrieval.MessageContext` objects.

        Returns:
            List of :class:`FeatureSet` objects.
        """
        results: list[FeatureSet] = []
        total = len(contexts)
        for ctx in contexts:
            try:
                results.append(self.engineer(ctx))
            except Exception:
                logger.error(
                    "Skipping message %s during feature engineering.",
                    ctx.message.message_id,
                )
        logger.info(
            "Feature engineering complete: %d/%d messages processed.",
            len(results), total,
        )
        return results

    # ------------------------------------------------------------------
    # Private: Trust
    # ------------------------------------------------------------------

    def _compute_trust(self, ctx: MessageContext) -> TrustFeatures:
        """Compute all trust signals and the composite trust_score.

        Logic:
        - For personal/group messages: sender familiarity and weighted
          engagement are the primary signals.
        - For group messages: group admin status adds a calibrated bonus.
        - For business messages: business verification and user relationship
          depth replace sender familiarity.
        - Trust is dampened (but not zeroed) when the sender is new.
        """
        h = ctx.history
        b = ctx.business
        g = ctx.group

        sender_fam = score_sender_familiarity(
            h.total_from_sender, h.total_opened, h.total_replied
        )
        biz_trust = score_business_trust(
            b.is_verified,
            b.domain_matches,
            b.account_age_days,
            b.sender_domain_age_days,
            b.user_reports_30d,
        ) if ctx.message.conversation_type == "business" else 0.0

        user_rel = score_user_relationship(
            b.user_has_relationship,
            b.user_activity_180d,
            b.user_msgs_opened_30d,
            b.user_msgs_replied_30d,
            b.user_has_opted_out,
        ) if ctx.message.conversation_type == "business" else 0.0

        grp_trust = score_group_sender_trust(
            g.user_is_sender_admin, g.group_type
        ) if ctx.message.conversation_type == "group" else 0.0

        w_eng = score_weighted_engagement(h.weighted_engagement)

        w = self._TRUST_W
        trust_score = clamp(
            sender_fam  * w["sender_familiarity"]
            + biz_trust * w["business_trust"]
            + user_rel  * w["user_relationship"]
            + grp_trust * w["group_sender_trust"]
            + w_eng     * w["weighted_engagement"]
        )

        return TrustFeatures(
            sender_familiarity=sender_fam,
            business_trust=biz_trust,
            user_relationship=user_rel,
            group_sender_trust=grp_trust,
            weighted_engagement=w_eng,
            trust_score=trust_score,
        )

    # ------------------------------------------------------------------
    # Private: Urgency
    # ------------------------------------------------------------------

    def _compute_urgency(self, ctx: MessageContext) -> UrgencyFeatures:
        """Compute all urgency signals and the composite urgency_score.

        Logic:
        - Text urgency and direct mention are message-level signals.
        - Context urgency is the group type baseline for group messages
          and the business category baseline for business messages.
          For personal messages it defaults to 0.40 (moderate).
        - Forward penalty reduces urgency because heavily-forwarded
          messages are rarely genuinely urgent for this specific user.
        """
        msg  = ctx.message
        g    = ctx.group
        b    = ctx.business
        ctype = msg.conversation_type

        text_urg     = score_text_urgency(msg.message_text)
        mention      = score_direct_mention(msg.message_text, msg.user_id)
        fwd_penalty  = score_forwarded_count_urgency(msg.forwarded_count)

        if ctype == "group":
            context_urg = score_group_type_urgency(g.group_type)
        elif ctype == "business":
            context_urg = score_business_category_urgency(b.category)
        else:
            # Personal: no structural urgency bonus — text + mention dominate
            context_urg = 0.40

        w = self._URGENCY_W
        raw_urgency = (
            text_urg    * w["text"]
            + mention   * w["mention"]
            + context_urg * w["context"]
            + (1.0 - fwd_penalty) * w["forward_factor"]
        )
        urgency_score = clamp(raw_urgency)

        return UrgencyFeatures(
            text_urgency=text_urg,
            direct_mention=mention,
            group_type_urgency=context_urg if ctype == "group" else 0.0,
            business_category_urgency=context_urg if ctype == "business" else 0.0,
            forward_penalty=fwd_penalty,
            urgency_score=urgency_score,
        )

    # ------------------------------------------------------------------
    # Private: Risk
    # ------------------------------------------------------------------

    def _compute_risk(self, ctx: MessageContext) -> RiskFeatures:
        """Compute all risk signals and the composite risk_score.

        Logic:
        - Prompt injection is a hard override: if detected (>= threshold),
          risk_score is forced to >= 0.95 regardless of other signals.
          This ensures injection messages are never routed to notify.
        - Business risk and sender report history are the two heaviest
          weighted signals for non-injection cases.
        - All signals are additive; the maximum is capped at 1.0.
        """
        msg  = ctx.message
        b    = ctx.business
        h    = ctx.history

        injection     = score_prompt_injection(msg.message_text)
        scam_kw       = score_scam_keywords(msg.message_text)
        biz_risk      = score_business_risk(
            b.is_verified, b.domain_matches,
            b.sender_domain_age_days, b.account_age_days, b.user_reports_30d,
        ) if msg.conversation_type == "business" else 0.0
        fwd_risk      = score_forwarded_risk(msg.forwarded_count)
        report_hist   = score_sender_report_history(
            h.total_reported, h.total_from_sender
        )
        repeat_unwant = score_repeated_unwanted(
            h.total_dismissed, h.total_muted, h.total_from_sender
        )
        unk_sender    = score_unknown_sender(
            h.has_history,
            msg.conversation_type,
            b.is_verified,
        )

        injection_detected = injection >= self._INJECTION_THRESHOLD

        if injection_detected:
            risk_score = clamp(max(injection, 0.95))
        else:
            w = self._RISK_W
            weighted_sum = clamp(
                scam_kw         * w["scam_keywords"]
                + biz_risk      * w["business_risk"]
                + fwd_risk      * w["forwarded_risk"]
                + report_hist   * w["sender_report"]
                + repeat_unwant * w["repeated_unwanted"]
                + unk_sender    * w["unknown_sender"]
            )
            # Max-pooling boost: when a high-confidence fraud signal dominates
            # (verified-sender impersonation or the user has reported this sender
            # before), the composite score must reflect that rather than being
            # diluted by low-valued signals in other categories.
            # We only pool on biz_risk and report_hist — not forwarded_risk,
            # which is a spam/annoyance signal, not a fraud signal.
            fraud_dominant = max(biz_risk, report_hist)
            if fraud_dominant >= 0.90:
                risk_score = clamp(max(weighted_sum, fraud_dominant * 0.80))
            elif fraud_dominant >= 0.75:
                risk_score = clamp(max(weighted_sum, fraud_dominant * 0.70))
            else:
                risk_score = weighted_sum

        return RiskFeatures(
            scam_keywords=scam_kw,
            prompt_injection=injection,
            business_risk=biz_risk,
            forwarded_risk=fwd_risk,
            sender_report_history=report_hist,
            repeated_unwanted=repeat_unwant,
            unknown_sender=unk_sender,
            injection_detected=injection_detected,
            risk_score=risk_score,
        )

    # ------------------------------------------------------------------
    # Private: Engagement
    # ------------------------------------------------------------------

    def _compute_engagement(self, ctx: MessageContext) -> EngagementFeatures:
        """Compute all engagement signals and the composite engagement_score.

        Logic:
        - Open and reply rates are the primary positive signal.
        - Dismissal rate reduces the score proportionally.
        - Reaction speed (available from message events) rewards fast
          responders and penalises messages that were left unread for hours.
        - For cold-start users all engagement signals default to 0.5
          (neutral) rather than 0.0 to avoid penalising new users unfairly.
        """
        h = ctx.history
        is_cold = ctx.user.is_cold_start

        open_eng     = score_open_engagement(h.open_rate, h.dismiss_rate)
        dismiss_pen  = score_dismissal_engagement(h.dismiss_rate)

        # Compute average reaction time from the recent event records
        reaction_times = [
            ev.reaction_time_minutes
            for ev in h.recent_events
            if ev is not None and ev.reaction_time_minutes is not None
        ]
        avg_reaction = (
            sum(reaction_times) / len(reaction_times)
            if reaction_times else None
        )
        react_speed = score_reaction_speed(avg_reaction)

        if is_cold:
            # Neutral defaults — don't punish cold-start users
            open_eng    = 0.50
            dismiss_pen = 0.50
            react_speed = 0.0

        w = self._ENGAGEMENT_W
        engagement_score = clamp(
            open_eng           * w["open_engagement"]
            + (1.0 - dismiss_pen) * w["dismiss_complement"]
            + react_speed      * w["reaction_speed"]
        )

        return EngagementFeatures(
            open_engagement=open_eng,
            dismiss_penalty=dismiss_pen,
            reaction_speed=react_speed if not is_cold else None,
            engagement_score=engagement_score,
        )

    # ------------------------------------------------------------------
    # Private: Notification Load
    # ------------------------------------------------------------------

    def _compute_load(self, ctx: MessageContext) -> NotificationLoadFeatures:
        """Compute notification pressure features.

        Logic:
        - Quiet hours penalty is the heaviest individual component because
          a notify during DND is a strong user-experience violation.
        - Volume + dismissal pressure captures notification fatigue.
        - is_overloaded is a hard bool used by the router to shift marginal
          messages from notify → digest.
        """
        u  = ctx.user
        n  = ctx.notification_load

        quiet_pen  = score_quiet_hours(u.is_in_dnd_window)
        vol_press  = score_notification_pressure(
            n.avg_daily_sent_7d,
            n.avg_daily_dismissed_7d,
            u.is_in_dnd_window,
        )

        w = self._LOAD_W
        pressure = clamp(
            quiet_pen * w["quiet_hours"]
            + vol_press * w["volume_dismiss"]
        )

        return NotificationLoadFeatures(
            quiet_hours_penalty=quiet_pen,
            volume_and_dismiss_pressure=vol_press,
            notification_pressure=pressure,
            is_overloaded=n.is_overloaded,
            is_in_dnd=u.is_in_dnd_window,
        )
