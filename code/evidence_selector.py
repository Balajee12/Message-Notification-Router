"""
evidence_selector.py
--------------------
Reusable evidence selection module that ranks historical messages by
relevance to a routing decision and returns the best IDs.

Why a dedicated module?
~~~~~~~~~~~~~~~~~~~~~~~
The context_builder pre-filters evidence candidates by event quality
(reported > muted > dismissed > replied > opened).  That filter is correct
for building the LLM prompt, but for the *final* output.csv the scoring
should also consider:
  - Semantic similarity to the current message (keyword overlap)
  - Same sender / same business / same group as the current message
  - Action alignment (negative evidence for mute, positive for notify)
  - Recency of the historical message

This module reranks the pre-filtered candidates using those signals and
returns the top-N most explanatory IDs.

Approach: weighted scoring (no embeddings required)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
We deliberately avoid vector embeddings here to keep the module:
  - Deterministic across runs
  - Fast (no model loading)
  - Easy to understand and audit

Keyword overlap is computed with a simple normalised Jaccard coefficient
on token sets.  This captures the most important surface-level similarity
(same OTP/scam phrases, same delivery keywords, same greeting patterns)
without requiring a sentence encoder.

For production scale, replace keyword_overlap_score() with a cosine
similarity over pre-computed sentence embeddings.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

from config import EVIDENCE_SEPARATOR, NO_EVIDENCE_SENTINEL
from context_builder import EnrichedContext
from models import MessageHistory, MessageEvent, RoutingResult
from utils import clamp, days_since, recency_weight, safe_ratio

logger = logging.getLogger(__name__)

# Maximum evidence IDs returned
_MAX_EVIDENCE: int = 5

# Score weights
_W = dict(
    sender_match   = 0.30,
    keyword_overlap= 0.25,
    event_quality  = 0.25,
    recency        = 0.15,
    action_align   = 0.05,
)


# ---------------------------------------------------------------------------
# ScoredEvidence
# ---------------------------------------------------------------------------

@dataclass
class ScoredEvidence:
    """One historical message evaluated as potential evidence.

    Attributes:
        message_id:      History message ID.
        score:           Composite relevance score in [0, 1].
        sender_match:    True when sender/business/group matches.
        keyword_score:   Jaccard keyword overlap score.
        event_quality:   Quality of the user's event reaction.
        recency_score:   How recent the historical message is.
        action_align:    Whether this evidence supports the routing action.
    """

    message_id: str
    score: float
    sender_match: bool
    keyword_score: float
    event_quality: float
    recency_score: float
    action_align: float


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _tokenise(text: str) -> set[str]:
    """Lowercase word tokenisation, stripping punctuation."""
    if not text:
        return set()
    return set(re.findall(r"\b[a-z]{3,}\b", text.lower()))


def keyword_overlap_score(text_a: str, text_b: str) -> float:
    """Normalised Jaccard similarity between two texts.

    Jaccard(A, B) = |A ∩ B| / |A ∪ B|

    Args:
        text_a: First text (current message).
        text_b: Second text (historical message).

    Returns:
        Float in [0.0, 1.0]; 0.0 when either text is empty.
    """
    tokens_a = _tokenise(text_a)
    tokens_b = _tokenise(text_b)
    if not tokens_a or not tokens_b:
        return 0.0
    intersection = tokens_a & tokens_b
    union        = tokens_a | tokens_b
    return len(intersection) / len(union)


def _event_quality_score(ev: Optional[MessageEvent], action: str) -> float:
    """Score how well the event outcome supports the routing action.

    For mute decisions: negative events (dismissed, muted, reported) are
    strong evidence.
    For notify decisions: positive events (opened quickly, replied) are
    strong evidence.
    For digest: mixed or moderate events are evidence.

    Args:
        ev:     The MessageEvent record (None if no event).
        action: The routing action being taken.

    Returns:
        Float in [0.0, 1.0].
    """
    if ev is None:
        return 0.20  # existence of history record is weak evidence

    if action == "mute":
        if ev.message_reported:   return 1.00
        if ev.muted_after_message:return 0.90
        if ev.notification_dismissed: return 0.70
        if not ev.message_opened: return 0.50
        return 0.15  # opened = user did NOT want to mute

    elif action == "notify":
        if ev.message_replied:    return 1.00
        if ev.message_opened:
            rt = ev.reaction_time_minutes or 120.0
            return clamp(1.0 - rt / 120.0) * 0.80 + 0.10
        return 0.05  # not opened = weak positive evidence

    else:  # digest
        if ev.message_opened and not ev.message_replied:
            return 0.70
        if ev.notification_dismissed:
            return 0.50
        return 0.30


def _sender_key_for_history(mh: MessageHistory) -> str:
    """Canonical sender key matching FeatureStore._sender_key logic."""
    return mh.business_id or mh.sender_user_id or mh.group_id or "unknown"


# ---------------------------------------------------------------------------
# EvidenceSelector
# ---------------------------------------------------------------------------

class EvidenceSelector:
    """Selects and ranks the best evidence IDs for a routing decision.

    Stateless — instantiate once and reuse.

    Args:
        max_evidence: Maximum number of IDs to return.  Default 5.
    """

    def __init__(self, max_evidence: int = _MAX_EVIDENCE) -> None:
        self._max = max_evidence

    def select(
        self,
        result: RoutingResult,
        enriched: EnrichedContext,
    ) -> tuple[str, list[ScoredEvidence]]:
        """Select the best evidence IDs for *result*.

        Selection process:
          1. Start from the pre-filtered candidates in EnrichedContext
             (already restricted to messages with event records).
          2. Score each candidate on sender match, keyword overlap,
             event quality, recency, and action alignment.
          3. Sort by score descending.
          4. Return top-N as semicolon-separated string.

        Args:
            result:   The routing decision (action is used for scoring).
            enriched: The enriched context with candidate IDs and history.

        Returns:
            (evidence_ids_string, scored_evidence_list)
            evidence_ids_string is "none" when no candidates qualify.
        """
        candidates  = enriched.evidence_candidates
        msg         = enriched.retrieved.message
        hist_msgs   = enriched.retrieved.history.recent_messages
        hist_events = enriched.retrieved.history.recent_events
        action      = result.action

        if not candidates or not hist_msgs:
            logger.debug("[%s] No evidence candidates.", result.message_id)
            return NO_EVIDENCE_SENTINEL, []

        # Build lookup: message_id → (MessageHistory, Optional[MessageEvent])
        hist_lookup: dict[str, tuple[MessageHistory, Optional[MessageEvent]]] = {}
        for mh, ev in zip(hist_msgs, hist_events):
            hist_lookup[mh.message_id] = (mh, ev)

        # Canonical sender key for the current message
        current_sender_key = (
            msg.business_id or msg.sender_user_id or msg.group_id or "unknown"
        )
        current_text = msg.message_text or ""
        now = datetime.utcnow()

        scored: list[ScoredEvidence] = []
        for eid in candidates:
            if eid not in hist_lookup:
                continue

            mh, ev = hist_lookup[eid]

            # Sender / business / group match
            hist_sender = _sender_key_for_history(mh)
            sender_match = (hist_sender == current_sender_key)

            # Keyword overlap
            kw_score = keyword_overlap_score(current_text, mh.message_text or "")

            # Event quality relative to routing action
            ev_quality = _event_quality_score(ev, action)

            # Recency
            age_days   = days_since(mh.created_at, now)
            rec_score  = recency_weight(age_days, half_life_days=30.0)

            # Action alignment bonus: sender_match + same action direction
            action_align = 1.0 if sender_match else 0.0

            # Composite score
            w = _W
            composite = clamp(
                (1.0 if sender_match else 0.0) * w["sender_match"]
                + kw_score     * w["keyword_overlap"]
                + ev_quality   * w["event_quality"]
                + rec_score    * w["recency"]
                + action_align * w["action_align"]
            )

            scored.append(ScoredEvidence(
                message_id=eid,
                score=composite,
                sender_match=sender_match,
                keyword_score=kw_score,
                event_quality=ev_quality,
                recency_score=rec_score,
                action_align=action_align,
            ))

        if not scored:
            return NO_EVIDENCE_SENTINEL, []

        # Sort by score descending
        scored.sort(key=lambda s: s.score, reverse=True)
        top = scored[: self._max]

        evidence_str = EVIDENCE_SEPARATOR.join(s.message_id for s in top)
        logger.debug(
            "[%s] Evidence selected: %d/%d candidates, top=%s",
            result.message_id, len(top), len(candidates), evidence_str,
        )
        return evidence_str, scored
