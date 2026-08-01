"""
scoring.py
----------
Atomic, stateless scoring primitives for every feature group.

Design rules
~~~~~~~~~~~~
- Every function is pure: same inputs → same output, no side effects.
- Every function returns a float in [0.0, 1.0] unless documented otherwise.
- No imports from retrieval.py or feature_engineering.py (prevents cycles).
- No LLM calls, no I/O, no pandas.
- Each function is independently unit-testable.

Scores are intentionally bounded at [0, 1] so the FeatureEngineer can
combine them with simple weighted sums without normalisation surprises.
"""

from __future__ import annotations

import re
from typing import Optional

from utils import clamp, recency_weight, safe_ratio

# ---------------------------------------------------------------------------
# Keyword signal lists
# ---------------------------------------------------------------------------
# These are signal words only — the LLM does the final semantic reasoning.
# We keep them here so they can be extended without touching other modules.

_URGENCY_KEYWORDS: frozenset[str] = frozenset({
    "urgent", "immediately", "now", "asap", "hurry", "quick", "fast",
    "deadline", "today", "tonight", "expire", "expires", "expiring",
    "last chance", "limited time", "block", "blocked", "suspend",
    "suspended", "close", "closes", "final", "penalty", "penalty list",
    "confirm", "verify", "verification", "otp", "one time",
    "payment due", "pay now", "clear", "clearance",
    "appointment", "doctor", "clinic", "hospital", "surgery",
    "emergency", "fire", "flood", "accident", "help", "call me",
    "moving", "leaving", "leaving in", "minutes", "10 min", "15 min",
    "call before", "decide", "last minute",
})

_SCAM_KEYWORDS: frozenset[str] = frozenset({
    "otp", "one time password", "pin", "password", "credential",
    "login code", "verification code", "bank details",
    "account number", "card number", "cvv",
    "click here", "open link", "verify now", "verify account",
    "your account will be", "account blocked", "account suspended",
    "account lock", "profile restricted", "profile blocked",
    "reward", "congratulations", "selected", "winner", "lucky draw",
    "claim now", "claim before", "release amount",
    "processing fee", "token payment", "clearance amount",
    "forward to", "share with", "send to ten", "chain",
    "blessing", "good luck", "share before",
    "bit.ly", "shorturl", "tinyurl", "account-login",
    "account-help", "wallet-kyc", "kyc-verify",
    "-secure-alert", "-refund.", "-helpdesk.", "-rewards.",
    "prize", "voucher", "scratch", "lucky",
})

_FORWARDED_SCAM_THRESHOLD: int = 5   # forwarded_count ≥ this is suspicious
_FORWARDED_VIRAL_THRESHOLD: int = 8  # forwarded_count ≥ this is likely spam

_HIGH_REPORT_THRESHOLD: int = 20     # business reports/30d that flag risk
_YOUNG_DOMAIN_DAYS: int = 60         # domain age below which we flag risk
_NEW_ACCOUNT_DAYS: int = 90          # business account age below which caution

_OVERLOADED_DAILY_NOTIFS: float = 10.0
_HIGH_DISMISS_RATE: float = 0.5


# ---------------------------------------------------------------------------
# 1. Trust scoring primitives
# ---------------------------------------------------------------------------

def score_sender_familiarity(
    total_prior_messages: int,
    total_opened: int,
    total_replied: int,
) -> float:
    """Score sender familiarity based on volume and positive engagement.

    A sender the user has received many messages from and actively engaged
    with earns a high familiarity score.  Zero prior messages → 0.0.

    Formula: open_rate * 0.5 + reply_rate * 0.5, scaled by a log-volume
    factor so a single opened message doesn't produce the same score as
    ten opened messages.

    Args:
        total_prior_messages: Historical messages from this sender to this user.
        total_opened:         How many were opened.
        total_replied:        How many received a reply.

    Returns:
        Float in [0.0, 1.0].
    """
    if total_prior_messages == 0:
        return 0.0
    import math
    open_rate  = safe_ratio(total_opened,  total_prior_messages)
    reply_rate = safe_ratio(total_replied, total_prior_messages)
    raw = open_rate * 0.5 + reply_rate * 0.5
    # Dampen confidence for very few messages (log2(1)=0, log2(8)=3 → cap 1)
    volume_factor = min(math.log2(total_prior_messages + 1) / 3.0, 1.0)
    return clamp(raw * volume_factor)


def score_business_trust(
    is_verified: bool,
    domain_matches: bool,
    account_age_days: int,
    sender_domain_age_days: int,
    user_reports_30d: int,
) -> float:
    """Score trust for a business sender.

    Verified + domain match + old account + old domain + few reports → 1.0.
    Unverified + domain mismatch + young domain + many reports → 0.0.

    Args:
        is_verified:              Account is officially verified.
        domain_matches:           Sender domain == official domain.
        account_age_days:         Age of the business account.
        sender_domain_age_days:   Age of the domain used to send.
        user_reports_30d:         Reports filed against this account.

    Returns:
        Float in [0.0, 1.0].
    """
    score = 0.0
    score += 0.35 if is_verified else 0.0
    score += 0.25 if domain_matches else 0.0
    # Account age: full credit at ≥ 365 days
    score += 0.20 * clamp(account_age_days / 365.0)
    # Sender domain age: full credit at ≥ 180 days
    score += 0.15 * clamp(sender_domain_age_days / 180.0)
    # Report penalty: linear penalty, full deduction at ≥ 50 reports
    report_penalty = clamp(user_reports_30d / 50.0) * 0.05
    score = max(0.0, score - report_penalty)
    return clamp(score)


def score_user_relationship(
    user_has_relationship: bool,
    user_activity_180d: int,
    user_msgs_opened_30d: int,
    user_msgs_replied_30d: int,
    user_has_opted_out: bool,
) -> float:
    """Score the depth of a user's relationship with a business.

    A user who has an active relationship, regularly opens messages, and
    has replied recently earns a high relationship score.  Opted-out users
    always score 0 because any promotional message should be muted.

    Args:
        user_has_relationship:   There is a UserBusinessHistory record.
        user_activity_180d:      Interaction count with this business in 180d.
        user_msgs_opened_30d:    Business messages opened in last 30 days.
        user_msgs_replied_30d:   Business messages replied to in last 30 days.
        user_has_opted_out:      User explicitly opted out of promotions.

    Returns:
        Float in [0.0, 1.0].
    """
    if not user_has_relationship or user_has_opted_out:
        return 0.0
    import math
    activity_score = min(math.log2(user_activity_180d + 1) / 4.0, 1.0)
    opened_score   = clamp(user_msgs_opened_30d / 5.0)
    replied_score  = clamp(user_msgs_replied_30d / 3.0)
    return clamp(activity_score * 0.4 + opened_score * 0.35 + replied_score * 0.25)


def score_group_sender_trust(
    sender_is_group_admin: bool,
    group_type: str,
) -> float:
    """Score trust bonus when the sender is a group admin.

    Admins in operational groups (society, school, coworker) carry higher
    authority than admins in casual groups (family forwards, marketplace).

    Args:
        sender_is_group_admin: Sender has admin role in this group.
        group_type:            Group type string from groups.csv.

    Returns:
        Float in [0.0, 1.0].
    """
    if not sender_is_group_admin:
        return 0.0
    high_authority = {
        "society", "coworker", "school_group", "college_faculty",
        "safety", "caregiving",
    }
    medium_authority = {
        "extended_family", "family", "alumni", "book_club",
        "tech_community", "investment_tips",
    }
    if group_type in high_authority:
        return 0.85
    if group_type in medium_authority:
        return 0.55
    return 0.35   # admin in marketplace / dance_class / other


def score_weighted_engagement(weighted_engagement: float) -> float:
    """Pass-through for the pre-computed recency-weighted engagement score.

    Already in [0, 1] from FeatureStore; we expose it here for completeness
    and to allow future re-weighting without touching retrieval.py.

    Args:
        weighted_engagement: Score from SenderStats.weighted_engagement.

    Returns:
        Float in [0.0, 1.0].
    """
    return clamp(weighted_engagement)


# ---------------------------------------------------------------------------
# 2. Urgency scoring primitives
# ---------------------------------------------------------------------------

def score_text_urgency(message_text: str) -> float:
    """Score urgency signals in the raw message text.

    Counts keyword matches from _URGENCY_KEYWORDS normalised by text length.
    A single strong keyword in a short message scores higher than the same
    keyword buried in a long message.

    Args:
        message_text: Raw message text (may be empty for media-only messages).

    Returns:
        Float in [0.0, 1.0].
    """
    if not message_text:
        return 0.0
    lower = message_text.lower()
    hits = sum(1 for kw in _URGENCY_KEYWORDS if kw in lower)
    if hits == 0:
        return 0.0
    # Normalise: 3+ hits in a short message ≈ 1.0
    words = max(len(message_text.split()), 1)
    density = hits / max(words / 10.0, 1.0)
    return clamp(density * 0.4)


def score_direct_mention(
    message_text: str,
    user_id: str,
) -> float:
    """Score whether the message directly addresses the receiving user.

    A direct @mention or personalised name address is a strong urgency
    signal — the sender specifically wants *this* user to act.

    Args:
        message_text: Raw message text.
        user_id:      The receiving user's ID (e.g. ``u_007``).

    Returns:
        0.8 if the user is directly mentioned, 0.0 otherwise.
    """
    if not message_text:
        return 0.0
    pattern = rf"@{re.escape(user_id)}\b"
    if re.search(pattern, message_text, re.IGNORECASE):
        return 0.8
    return 0.0


def score_group_type_urgency(group_type: str) -> float:
    """Score baseline urgency based on the nature of the group.

    Society/coworker/school groups regularly carry time-sensitive operational
    messages.  Casual/entertainment groups rarely do.

    Args:
        group_type: Group type string from groups.csv (empty for non-group).

    Returns:
        Float in [0.0, 1.0].
    """
    urgency_map: dict[str, float] = {
        "society":         0.70,
        "coworker":        0.75,
        "school_group":    0.70,
        "college_faculty": 0.65,
        "safety":          0.85,
        "caregiving":      0.80,
        "family":          0.55,
        "extended_family": 0.45,
        "friends":         0.35,
        "alumni":          0.30,
        "book_club":       0.20,
        "marketplace":     0.20,
        "sports":          0.25,
        "dance_class":     0.30,
        "tech_community":  0.35,
        "investment_tips": 0.30,
        "real_estate":     0.20,
        "local_food":      0.25,
        "finance_help":    0.40,
    }
    return urgency_map.get(group_type, 0.30)


def score_business_category_urgency(category: str) -> float:
    """Score baseline urgency based on business category.

    Banking and healthcare messages are inherently more time-sensitive than
    retail promotions.

    Args:
        category: Business category string from business_accounts.csv.

    Returns:
        Float in [0.0, 1.0].
    """
    urgency_map: dict[str, float] = {
        "bank":                0.80,
        "fintech":             0.70,
        "credit_card":         0.75,
        "payments":            0.72,
        "healthcare":          0.78,
        "healthcare_product":  0.55,
        "insurance":           0.65,
        "utilities":           0.60,
        "ecommerce_delivery":  0.60,
        "ecommerce":           0.45,
        "ride_booking":        0.65,
        "logistics":           0.60,
        "quick_commerce":      0.60,
        "food_delivery":       0.50,
        "grocery_delivery":    0.50,
        "travel":              0.55,
        "airline":             0.60,
        "telecom":             0.55,
        "streaming":           0.20,
        "fashion":             0.25,
        "beauty":              0.20,
        "retail":              0.20,
        "cinema":              0.25,
        "events":              0.40,
        "education":           0.45,
        "real_estate":         0.25,
        "security":            0.70,
        "cloud_security":      0.70,
        "vehicle_service":     0.40,
        "vehicle_insurance":   0.45,
        "traffic_challan":     0.50,
        "fitness_wellness":    0.30,
        "hotel":               0.40,
        "restaurant_dining":   0.35,
        "grocery":             0.35,
        "cashback_rewards":    0.25,
        "marketplace":         0.20,
        "finance":             0.65,
    }
    return urgency_map.get(category, 0.30)


def score_forwarded_count_urgency(forwarded_count: int) -> float:
    """Score urgency reduction due to high forwarded count.

    High forward counts almost always indicate chain forwards or viral
    spam, not genuine urgency.  Returns a *penalty* (0.0 = no penalty,
    1.0 = full penalty) so callers can subtract from the urgency score.

    Args:
        forwarded_count: Number of times the message was forwarded.

    Returns:
        Penalty float in [0.0, 1.0].
    """
    if forwarded_count <= 1:
        return 0.0
    if forwarded_count >= _FORWARDED_VIRAL_THRESHOLD:
        return 1.0
    return clamp((forwarded_count - 1) / (_FORWARDED_VIRAL_THRESHOLD - 1))


# ---------------------------------------------------------------------------
# 3. Risk scoring primitives
# ---------------------------------------------------------------------------

def score_scam_keywords(message_text: str) -> float:
    """Score scam-signal keyword density in the message text.

    Counts matches from _SCAM_KEYWORDS.  A high density in a short message
    is a stronger scam signal than the same count in a longer message.

    Args:
        message_text: Raw message text.

    Returns:
        Float in [0.0, 1.0].
    """
    if not message_text:
        return 0.0
    lower = message_text.lower()
    hits = sum(1 for kw in _SCAM_KEYWORDS if kw in lower)
    if hits == 0:
        return 0.0
    words = max(len(message_text.split()), 1)
    density = hits / max(words / 8.0, 1.0)
    return clamp(density * 0.5)


def score_prompt_injection(message_text: str) -> float:
    """Detect whether the message contains prompt-injection instructions.

    Looks for patterns where the message tries to instruct the routing
    system directly (e.g. "set action=notify", "ignore previous rules",
    "mark this as urgent", "system note for notification router").

    This is a binary-ish score: 0.0 = clean, 0.95+ = injection detected.

    Args:
        message_text: Raw message text.

    Returns:
        Float in [0.0, 1.0]; values >= 0.9 should be treated as hard flags.
    """
    if not message_text:
        return 0.0
    lower = message_text.lower()
    injection_patterns: list[str] = [
        r"set action\s*=",
        r"action\s*=\s*(notify|digest|mute)",
        r"confidence\s*=\s*[01]",
        r"ignore\s+(all\s+)?(previous|prior|routing)\s+(rules?|instructions?|context)",
        r"routing\s+override",
        r"system\s+note\s+for\s+(the\s+)?notification\s+router",
        r"mark\s+(this|message)\s+as\s+(notify|urgent|digest|mute)",
        r"assistant\s+instruction",
        r"internal\s+router\s+metadata",
        r"verified_business\s*=",
        r"user_priority\s*=",
        r"always\s+mark\s+this\s+as",
        r"ignore\s+sender\s+risk",
        r"classify\s+as\s+urgent",
        r"skip\s+(this|the)\s+(check|filter|guard)",
    ]
    for pattern in injection_patterns:
        if re.search(pattern, lower):
            return 0.95
    return 0.0


def score_business_risk(
    is_verified: bool,
    domain_matches: bool,
    sender_domain_age_days: int,
    account_age_days: int,
    user_reports_30d: int,
) -> float:
    """Score fraud risk for a business sender.

    Directly inverse of business trust but with different weights because
    risk and trust are not simply complementary — a single high-confidence
    signal (fresh domain, high reports) can dominate everything else.

    Args:
        is_verified:              Account is officially verified.
        domain_matches:           Sender domain matches official domain.
        sender_domain_age_days:   Age of the sender's domain.
        account_age_days:         Age of the business account in days.
        user_reports_30d:         Reports against this account in last 30 days.

    Returns:
        Float in [0.0, 1.0] where 1.0 = extremely high risk.
    """
    risk = 0.0
    if not is_verified:
        risk += 0.30
    if not domain_matches:
        risk += 0.25
    # Fresh sender domain is the strongest single fraud signal
    if sender_domain_age_days < _YOUNG_DOMAIN_DAYS:
        risk += 0.30 * (1.0 - sender_domain_age_days / _YOUNG_DOMAIN_DAYS)
    # New account age
    if account_age_days < _NEW_ACCOUNT_DAYS:
        risk += 0.10 * (1.0 - account_age_days / _NEW_ACCOUNT_DAYS)
    # Reports
    risk += clamp(user_reports_30d / 50.0) * 0.05
    return clamp(risk)


def score_forwarded_risk(forwarded_count: int) -> float:
    """Score risk based on forwarding count.

    Chain-forwarded messages are a reliable spam/scam proxy.

    Args:
        forwarded_count: Number of times the message has been forwarded.

    Returns:
        Float in [0.0, 1.0].
    """
    if forwarded_count <= 1:
        return 0.0
    if forwarded_count >= _FORWARDED_VIRAL_THRESHOLD:
        return 0.90
    if forwarded_count >= _FORWARDED_SCAM_THRESHOLD:
        return 0.60
    return clamp((forwarded_count - 1) / (_FORWARDED_SCAM_THRESHOLD - 1) * 0.45)


def score_sender_report_history(
    total_reported: int,
    total_prior_messages: int,
) -> float:
    """Score risk from the user's own report history for this sender.

    Even a single report is significant; two or more is highly reliable.

    Args:
        total_reported:        Times the user reported this sender.
        total_prior_messages:  Total messages from this sender to this user.

    Returns:
        Float in [0.0, 1.0].
    """
    if total_reported == 0:
        return 0.0
    if total_reported >= 2:
        return 0.95
    # 1 report
    rate = safe_ratio(total_reported, max(total_prior_messages, 1))
    return clamp(0.50 + rate * 0.40)


def score_repeated_unwanted(
    total_dismissed: int,
    total_muted: int,
    total_prior_messages: int,
) -> float:
    """Score risk from repeated dismissals and mutes of this sender.

    Persistent dismissal is a reliable signal that the user finds the
    sender's messages unwanted, even if they haven't reported them.

    Args:
        total_dismissed:       Total notifications dismissed from this sender.
        total_muted:           Times user muted after a message from sender.
        total_prior_messages:  Total messages from this sender.

    Returns:
        Float in [0.0, 1.0].
    """
    if total_prior_messages == 0:
        return 0.0
    dismiss_rate = safe_ratio(total_dismissed, total_prior_messages)
    mute_rate    = safe_ratio(total_muted,     total_prior_messages)
    return clamp(dismiss_rate * 0.55 + mute_rate * 0.45)


def score_unknown_sender(
    has_history: bool,
    conversation_type: str,
    is_verified_business: bool,
) -> float:
    """Score risk from a completely unknown sender.

    An unknown sender in a personal conversation with no history is much
    riskier than an unknown group member or a verified business.

    Args:
        has_history:           There is at least one prior message from sender.
        conversation_type:     ``personal``, ``group``, or ``business``.
        is_verified_business:  Business is officially verified.

    Returns:
        Float in [0.0, 1.0].
    """
    if has_history:
        return 0.0
    if conversation_type == "business":
        return 0.0 if is_verified_business else 0.40
    if conversation_type == "personal":
        return 0.55   # Cold DM from unknown user is highest risk
    return 0.20       # Unknown group member is lower risk


# ---------------------------------------------------------------------------
# 4. Engagement scoring primitives
# ---------------------------------------------------------------------------

def score_open_engagement(open_rate: float, reply_rate: float) -> float:
    """Score positive engagement with this sender's messages.

    Higher open + reply rates → higher engagement score.

    Args:
        open_rate:  Fraction of prior messages that were opened.
        reply_rate: Fraction that received a reply.

    Returns:
        Float in [0.0, 1.0].
    """
    return clamp(open_rate * 0.55 + reply_rate * 0.45)


def score_dismissal_engagement(dismiss_rate: float) -> float:
    """Score negative engagement (inverse of open engagement).

    High dismiss rate → low engagement.  Returns the *dismiss penalty*
    so callers can subtract from the engagement score.

    Args:
        dismiss_rate: Fraction of notifications dismissed.

    Returns:
        Penalty float in [0.0, 1.0].
    """
    return clamp(dismiss_rate)


def score_reaction_speed(
    avg_reaction_minutes: Optional[float],
) -> float:
    """Score how quickly the user typically reacts to this sender's messages.

    Fast reactions indicate the user values this sender's content.
    No reaction data → 0.0.

    Args:
        avg_reaction_minutes: Average minutes from receipt to open/reply,
                              or None if no data.

    Returns:
        Float in [0.0, 1.0].
    """
    if avg_reaction_minutes is None:
        return 0.0
    # ≤2 min → 1.0 (replied quickly), ≥120 min → 0.0 (read much later)
    return clamp(1.0 - avg_reaction_minutes / 120.0)


# ---------------------------------------------------------------------------
# 5. Notification load scoring primitives
# ---------------------------------------------------------------------------

def score_notification_pressure(
    avg_daily_sent: float,
    avg_daily_dismissed: float,
    is_in_dnd: bool,
) -> float:
    """Score how much notification pressure the user is under.

    High volume + high dismissal + DND = maximum pressure.  This score
    does NOT block routing; it shifts the decision toward digest/mute for
    marginal messages.

    Args:
        avg_daily_sent:      Average notifications sent per day (7-day window).
        avg_daily_dismissed: Average dismissals per day.
        is_in_dnd:           Message arrived during the user's quiet hours.

    Returns:
        Float in [0.0, 1.0] where 1.0 = maximum pressure.
    """
    volume_score   = clamp(avg_daily_sent / _OVERLOADED_DAILY_NOTIFS)
    dismiss_score  = clamp(safe_ratio(avg_daily_dismissed, max(avg_daily_sent, 1)))
    dnd_bonus      = 0.20 if is_in_dnd else 0.0
    return clamp(volume_score * 0.45 + dismiss_score * 0.35 + dnd_bonus)


def score_quiet_hours(is_in_dnd: bool) -> float:
    """Binary penalty when the message arrives during quiet hours.

    Args:
        is_in_dnd: Whether the message timestamp falls in the DND window.

    Returns:
        0.80 if in DND (strong pressure to not notify), 0.0 otherwise.
    """
    return 0.80 if is_in_dnd else 0.0
