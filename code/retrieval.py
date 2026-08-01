"""
retrieval.py
------------
Retrieval Engine: assembles a fully structured MessageContext for every
incoming message before any AI reasoning takes place.

Architecture
~~~~~~~~~~~~
RetrievalEngine  ──uses──▶  FeatureStore  ──wraps──▶  DatasetBundle

MessageContext is the single output object — a frozen snapshot of every
piece of context the routing engine will need for one message.  It carries:
  • UserContext           — profile, DND, 30-day behaviour stats
  • GroupContext          — group metadata + this user's membership record
  • BusinessContext       — verification, domain trust, user relationship
  • HistoricalContext     — prior messages from the same sender + event outcomes
  • NotificationLoadContext — recent daily notification volume

Nothing in this file makes routing decisions or calls any external API.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from feature_store import FeatureStore, SenderStats
from models import (
    BusinessAccount,
    DailyNotificationSummary,
    Group,
    GroupMember,
    ImageRecord,
    Message,
    MessageEvent,
    MessageHistory,
    User,
    UserBusinessHistory,
    VoiceNoteRecord,
)
from utils import (
    clamp,
    days_since,
    is_within_dnd_window,
    recency_weight,
    safe_ratio,
    truncate,
)

logger = logging.getLogger(__name__)

# Maximum historical messages surfaced per retrieval call.
_MAX_HISTORY_ITEMS: int = 10
# Window (days) for "recent" history in the historical context.
_RECENT_HISTORY_DAYS: float = 30.0


# ---------------------------------------------------------------------------
# Sub-context dataclasses
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class UserContext:
    """Everything the router needs to know about the receiving user.

    Attributes:
        user:                    Raw User object (None for cold-start users).
        user_id:                 Receiving user ID (always present).
        is_cold_start:           True when no User profile exists.
        dnd_window_raw:          Raw DND string e.g. ``"22:00-07:00"``.
        is_in_dnd_window:        True when message arrived during quiet hours.
        messages_opened_30d:     Messages opened in last 30 days.
        messages_replied_30d:    Messages replied to in last 30 days.
        notifications_dismissed_30d: Notifications dismissed in last 30 days.
        messages_reported_30d:   Messages reported in last 30 days.
        open_rate_30d:           Fraction of received messages that were opened.
        dismiss_rate_30d:        Fraction of notifications dismissed.
        report_rate_30d:         Fraction of messages reported.
        avg_daily_notifications: Average daily notification count (last 7 days).
        avg_daily_dismissals:    Average daily dismissal count (last 7 days).
    """

    user: Optional[User]
    user_id: str
    is_cold_start: bool
    dnd_window_raw: str
    is_in_dnd_window: bool
    messages_opened_30d: int
    messages_replied_30d: int
    notifications_dismissed_30d: int
    messages_reported_30d: int
    open_rate_30d: float
    dismiss_rate_30d: float
    report_rate_30d: float
    avg_daily_notifications: float
    avg_daily_dismissals: float


@dataclass(frozen=True)
class GroupContext:
    """Everything the router needs to know about the source group.

    Only populated when ``conversation_type == 'group'``.

    Attributes:
        group:                   Raw Group object (None if not a group message).
        group_id:                Group ID (None for non-group messages).
        group_type:              E.g. ``family``, ``society``, ``coworker``.
        member_count:            Total group members.
        admin_count:             Total group admins.
        messages_30d:            Group message volume last 30 days.
        user_role:               ``member`` or ``admin`` for the receiving user.
        user_is_admin:           True when the user is a group admin.
        user_is_sender_admin:    True when the *sender* is a group admin.
        group_muted_by_user:     True when the user has muted this group.
        user_messages_sent_30d:  Messages this user sent in the group.
        user_messages_read_30d:  Messages this user read in the group.
        user_replies_sent_30d:   Replies this user sent in the group.
        user_notifications_dismissed_30d: Group notifications user dismissed.
        membership:              Raw GroupMember object for the receiving user.
        sender_membership:       Raw GroupMember for the sender (if available).
    """

    group: Optional[Group]
    group_id: Optional[str]
    group_type: str
    member_count: int
    admin_count: int
    messages_30d: int
    user_role: str
    user_is_admin: bool
    user_is_sender_admin: bool
    group_muted_by_user: bool
    user_messages_sent_30d: int
    user_messages_read_30d: int
    user_replies_sent_30d: int
    user_notifications_dismissed_30d: int
    membership: Optional[GroupMember]
    sender_membership: Optional[GroupMember]


@dataclass(frozen=True)
class BusinessContext:
    """Everything the router needs to know about a business sender.

    Only populated when ``conversation_type == 'business'``.

    Attributes:
        business:                  Raw BusinessAccount (None if unknown sender).
        business_id:               Business ID (None for non-business messages).
        is_verified:               Account is officially verified.
        is_suspicious:             Heuristic flag from BusinessAccount.is_suspicious.
        domain_matches:            Sender domain == official domain.
        official_domain:           Brand's known domain.
        sender_domain:             Domain actually used in messages.
        sender_domain_age_days:    Age of the sender domain in days.
        account_age_days:          Age of the business account in days.
        user_reports_30d:          Reports filed against this account in 30 days.
        category:                  Business category (e.g. ``bank``, ``ecommerce``).
        user_has_relationship:     User has a prior relationship record.
        user_relationship_reason:  Why the user knows this account.
        user_allows_promotions:    User has opted into promotions.
        user_has_opted_out:        User has explicitly opted out.
        user_activity_180d:        Interactions with this business in 180 days.
        user_msgs_opened_30d:      Business messages user opened in 30 days.
        user_msgs_dismissed_30d:   Business messages user dismissed in 30 days.
        user_msgs_replied_30d:     Business messages user replied to in 30 days.
        last_activity_at:          Most recent activity timestamp.
        last_reply_at:             Most recent reply timestamp.
        ubh:                       Raw UserBusinessHistory object (may be None).
    """

    business: Optional[BusinessAccount]
    business_id: Optional[str]
    is_verified: bool
    is_suspicious: bool
    domain_matches: bool
    official_domain: str
    sender_domain: str
    sender_domain_age_days: int
    account_age_days: int
    user_reports_30d: int
    category: str
    user_has_relationship: bool
    user_relationship_reason: str
    user_allows_promotions: bool
    user_has_opted_out: bool
    user_activity_180d: int
    user_msgs_opened_30d: int
    user_msgs_dismissed_30d: int
    user_msgs_replied_30d: int
    last_activity_at: Optional[datetime]
    last_reply_at: Optional[datetime]
    ubh: Optional[UserBusinessHistory]


@dataclass(frozen=True)
class HistoricalContext:
    """Prior messages from the same sender + the user's recorded reactions.

    Attributes:
        sender_key:              Canonical sender identifier used for lookups.
        sender_stats:            Pre-computed SenderStats (None if no history).
        recent_messages:         Up to _MAX_HISTORY_ITEMS most-recent messages
                                 from this sender, newest first.
        recent_events:           MessageEvent records paired with recent_messages
                                 (same index ordering).
        total_from_sender:       Total historical messages from this sender.
        total_opened:            Times user opened messages from this sender.
        total_replied:           Times user replied to this sender.
        total_dismissed:         Times user dismissed from this sender.
        total_muted:             Times user muted after message from this sender.
        total_reported:          Times user reported this sender.
        open_rate:               Fraction opened.
        dismiss_rate:            Fraction dismissed.
        report_rate:             Fraction reported.
        is_sender_trusted:       Heuristic: open_rate >= 0.5, no reports.
        is_sender_unwanted:      Heuristic: dismiss_rate > 0.5 or any reports.
        weighted_engagement:     Recency-weighted engagement score [0, 1].
        last_message_at:         Timestamp of most recent message from sender.
        days_since_last_message: Float days since last_message_at.
        has_history:             True when any prior messages exist.
        evidence_message_ids:    Ordered list of message IDs available as evidence.
    """

    sender_key: str
    sender_stats: Optional[SenderStats]
    recent_messages: list[MessageHistory]
    recent_events: list[Optional[MessageEvent]]
    total_from_sender: int
    total_opened: int
    total_replied: int
    total_dismissed: int
    total_muted: int
    total_reported: int
    open_rate: float
    dismiss_rate: float
    report_rate: float
    is_sender_trusted: bool
    is_sender_unwanted: bool
    weighted_engagement: float
    last_message_at: Optional[datetime]
    days_since_last_message: Optional[float]
    has_history: bool
    evidence_message_ids: list[str]


@dataclass(frozen=True)
class NotificationLoadContext:
    """Recent notification volume and dismissal pressure for the receiving user.

    Attributes:
        latest_summary:          Most-recent DailyNotificationSummary (may be None).
        recent_summaries:        Up to 7 most-recent daily summaries.
        avg_daily_sent_7d:       Average notifications sent per day over 7 days.
        avg_daily_dismissed_7d:  Average dismissals per day over 7 days.
        dismissal_rate_7d:       avg dismissed / avg sent, clamped to [0, 1].
        is_overloaded:           True when avg_daily_sent >= 10 or
                                 dismissal_rate >= 0.5 — user may be notification-fatigued.
    """

    latest_summary: Optional[DailyNotificationSummary]
    recent_summaries: list[DailyNotificationSummary]
    avg_daily_sent_7d: float
    avg_daily_dismissed_7d: float
    dismissal_rate_7d: float
    is_overloaded: bool


@dataclass(frozen=True)
class MediaContext:
    """Media metadata for image or voice messages.

    The actual OCR/ASR content is filled in later by the MediaAnalyzer.
    This layer only resolves the file path so the analyzer knows what to load.

    Attributes:
        has_media:      True when the message has an image or voice attachment.
        media_type:     ``image``, ``voice``, or empty string.
        media_id:       Linked media ID.
        file_path:      Absolute path to the media file (None if not found).
        image_record:   Raw ImageRecord (None if not an image message).
        voice_record:   Raw VoiceNoteRecord (None if not a voice message).
    """

    has_media: bool
    media_type: str
    media_id: Optional[str]
    file_path: Optional[str]
    image_record: Optional[ImageRecord]
    voice_record: Optional[VoiceNoteRecord]


# ---------------------------------------------------------------------------
# Root context object
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MessageContext:
    """Complete retrieval snapshot for a single incoming message.

    This is the sole output of :class:`RetrievalEngine.retrieve`.
    Every downstream component (safety guard, router, confidence calibrator)
    reads from this object — nothing reads the raw DatasetBundle directly.

    Attributes:
        message:       The incoming message being classified.
        user:          User profile context.
        group:         Group context (fields are empty defaults for non-group).
        business:      Business context (fields are empty defaults for non-business).
        history:       Historical context from same sender.
        notification_load: Recent notification volume for the user.
        media:         Media metadata (OCR/ASR content added later).
        retrieved_at:  UTC timestamp when this context was assembled.
    """

    message: Message
    user: UserContext
    group: GroupContext
    business: BusinessContext
    history: HistoricalContext
    notification_load: NotificationLoadContext
    media: MediaContext
    retrieved_at: datetime = field(default_factory=datetime.utcnow)

    def summary(self) -> str:
        """Return a compact one-line diagnostic string for logging."""
        return (
            f"msg={self.message.message_id} "
            f"user={self.message.user_id} "
            f"type={self.message.conversation_type} "
            f"dnd={self.user.is_in_dnd_window} "
            f"biz_suspicious={self.business.is_suspicious} "
            f"sender_trusted={self.history.is_sender_trusted} "
            f"sender_unwanted={self.history.is_sender_unwanted} "
            f"history={self.history.total_from_sender} "
            f"media={self.media.media_type or 'none'}"
        )


# ---------------------------------------------------------------------------
# RetrievalEngine
# ---------------------------------------------------------------------------

class RetrievalEngine:
    """Assembles a :class:`MessageContext` for any incoming message.

    Instantiate once and call :meth:`retrieve` for each message.
    All expensive index-building happened at :class:`~feature_store.FeatureStore`
    construction time — every :meth:`retrieve` call is pure O(1) dict lookups
    plus O(k) list operations bounded by _MAX_HISTORY_ITEMS.

    Args:
        store: A fully built :class:`~feature_store.FeatureStore`.
    """

    def __init__(self, store: FeatureStore) -> None:
        self._store = store

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def retrieve(self, message: Message) -> MessageContext:
        """Assemble and return a complete :class:`MessageContext`.

        Args:
            message: The incoming :class:`~models.Message` to classify.

        Returns:
            A fully populated, immutable :class:`MessageContext`.

        Raises:
            Exception: Any unexpected error is caught, logged, and re-raised
                       so the caller can decide how to handle it.
        """
        try:
            user_ctx   = self._retrieve_user_context(message)
            group_ctx  = self._retrieve_group_context(message)
            biz_ctx    = self._retrieve_business_context(message)
            hist_ctx   = self._retrieve_historical_context(message)
            load_ctx   = self._retrieve_notification_load(message)
            media_ctx  = self._retrieve_media_context(message)

            ctx = MessageContext(
                message=message,
                user=user_ctx,
                group=group_ctx,
                business=biz_ctx,
                history=hist_ctx,
                notification_load=load_ctx,
                media=media_ctx,
            )
            logger.debug("Retrieved context: %s", ctx.summary())
            return ctx

        except Exception:
            logger.exception(
                "RetrievalEngine failed for message_id=%s", message.message_id
            )
            raise


    # ------------------------------------------------------------------
    # Private retrieval methods
    # ------------------------------------------------------------------

    def _retrieve_user_context(self, message: Message) -> UserContext:
        """Retrieve the receiving user's profile and notification behaviour.

        Steps:
          1. Look up User by user_id (O(1)).
          2. Fetch parsed DND window from cache (O(1)).
          3. Check if message timestamp falls inside the DND window.
          4. Compute open/dismiss/report rates from 30-day counters.
          5. Fetch recent daily notification averages from store.

        Cold-start: if user_id is not in the store, all numeric fields
        default to 0 / 0.0 and is_cold_start is set to True.
        """
        uid  = message.user_id
        user = self._store.get_user(uid)
        is_cold = user is None

        opened    = user.messages_opened_30d if user else 0
        replied   = user.messages_replied_30d if user else 0
        dismissed = user.notifications_dismissed_30d if user else 0
        reported  = user.messages_reported_30d if user else 0

        # Total messages received ≈ opened + dismissed (rough denominator)
        total_received = opened + dismissed
        open_rate    = safe_ratio(opened,    total_received)
        dismiss_rate = safe_ratio(dismissed, total_received)
        report_rate  = safe_ratio(reported,  max(total_received, 1))

        dnd_window = self._store.get_dnd_window(uid)
        in_dnd = (
            is_within_dnd_window(message.created_at, dnd_window)
            if message.created_at and dnd_window
            else False
        )

        return UserContext(
            user=user,
            user_id=uid,
            is_cold_start=is_cold,
            dnd_window_raw=user.do_not_disturb_window if user else "",
            is_in_dnd_window=in_dnd,
            messages_opened_30d=opened,
            messages_replied_30d=replied,
            notifications_dismissed_30d=dismissed,
            messages_reported_30d=reported,
            open_rate_30d=open_rate,
            dismiss_rate_30d=dismiss_rate,
            report_rate_30d=report_rate,
            avg_daily_notifications=self._store.avg_daily_notifications(uid),
            avg_daily_dismissals=self._store.avg_daily_dismissals(uid),
        )


    def _retrieve_group_context(self, message: Message) -> GroupContext:
        """Retrieve group metadata and the user's membership record.

        For non-group messages all fields default to empty/False/0 so the
        router always has a GroupContext to read from without None checks.

        Steps:
          1. Short-circuit if conversation_type != 'group'.
          2. Look up Group by group_id (O(1)).
          3. Look up the receiving user's GroupMember record (O(members)).
          4. Look up the sender's GroupMember record (O(members)).
          5. Determine whether the sender is an admin.
        """
        from config import CONV_GROUP

        gid = message.group_id
        if message.conversation_type != CONV_GROUP or not gid:
            return GroupContext(
                group=None, group_id=None, group_type="", member_count=0,
                admin_count=0, messages_30d=0, user_role="member",
                user_is_admin=False, user_is_sender_admin=False,
                group_muted_by_user=False, user_messages_sent_30d=0,
                user_messages_read_30d=0, user_replies_sent_30d=0,
                user_notifications_dismissed_30d=0, membership=None,
                sender_membership=None,
            )

        group = self._store.get_group(gid)
        membership = self._store.get_group_membership(message.user_id, gid)

        sender_membership: Optional[GroupMember] = None
        if message.sender_user_id:
            sender_membership = self._store.get_group_membership(
                message.sender_user_id, gid
            )

        user_is_sender_admin = (
            sender_membership is not None and sender_membership.role == "admin"
        )

        return GroupContext(
            group=group,
            group_id=gid,
            group_type=group.group_type if group else "",
            member_count=group.member_count if group else 0,
            admin_count=group.admin_count if group else 0,
            messages_30d=group.messages_30d if group else 0,
            user_role=membership.role if membership else "member",
            user_is_admin=membership.role == "admin" if membership else False,
            user_is_sender_admin=user_is_sender_admin,
            group_muted_by_user=membership.group_muted_by_user if membership else False,
            user_messages_sent_30d=membership.messages_sent_30d if membership else 0,
            user_messages_read_30d=membership.messages_read_30d if membership else 0,
            user_replies_sent_30d=membership.replies_sent_30d if membership else 0,
            user_notifications_dismissed_30d=(
                membership.notifications_dismissed_30d if membership else 0
            ),
            membership=membership,
            sender_membership=sender_membership,
        )


    def _retrieve_business_context(self, message: Message) -> BusinessContext:
        """Retrieve business trust signals and the user's relationship history.

        For non-business messages all fields default to empty/False/0.

        Steps:
          1. Short-circuit if conversation_type != 'business'.
          2. Look up BusinessAccount (O(1)).
          3. Look up UserBusinessHistory for (user_id, business_id) (O(1)).
          4. Extract all trust signals and relationship fields.

        Key signals surfaced:
          - is_suspicious:      Unverified, young domain, or high report count.
          - domain_matches:     Sender uses the brand's known domain.
          - user_has_opted_out: User explicitly opted out of promotions.
        """
        from config import CONV_BUSINESS

        bid = message.business_id
        if message.conversation_type != CONV_BUSINESS or not bid:
            return BusinessContext(
                business=None, business_id=None, is_verified=False,
                is_suspicious=False, domain_matches=False,
                official_domain="", sender_domain="",
                sender_domain_age_days=0, account_age_days=0,
                user_reports_30d=0, category="",
                user_has_relationship=False, user_relationship_reason="",
                user_allows_promotions=False, user_has_opted_out=False,
                user_activity_180d=0, user_msgs_opened_30d=0,
                user_msgs_dismissed_30d=0, user_msgs_replied_30d=0,
                last_activity_at=None, last_reply_at=None, ubh=None,
            )

        biz = self._store.get_business(bid)
        ubh = self._store.get_user_business_history(message.user_id, bid)

        return BusinessContext(
            business=biz,
            business_id=bid,
            is_verified=biz.verified if biz else False,
            is_suspicious=biz.is_suspicious if biz else True,
            domain_matches=biz.domain_matches if biz else False,
            official_domain=biz.official_domain if biz else "",
            sender_domain=biz.domain_used_by_sender if biz else "",
            sender_domain_age_days=biz.domain_used_by_sender_age_days if biz else 0,
            account_age_days=biz.account_age_days if biz else 0,
            user_reports_30d=biz.user_reports_30d if biz else 0,
            category=biz.category if biz else "",
            user_has_relationship=ubh is not None,
            user_relationship_reason=ubh.why_user_knows_account if ubh else "",
            user_allows_promotions=ubh.allows_promotions if ubh else False,
            user_has_opted_out=ubh.has_opted_out if ubh else False,
            user_activity_180d=ubh.activity_count_180d if ubh else 0,
            user_msgs_opened_30d=ubh.messages_opened_30d if ubh else 0,
            user_msgs_dismissed_30d=ubh.messages_dismissed_30d if ubh else 0,
            user_msgs_replied_30d=ubh.messages_replied_30d if ubh else 0,
            last_activity_at=ubh.last_activity_at if ubh else None,
            last_reply_at=ubh.last_reply_at if ubh else None,
            ubh=ubh,
        )


    def _derive_sender_key(self, message: Message) -> str:
        """Canonical sender identifier used to key the history indices.

        Matches the logic in FeatureStore._sender_key() so lookups align.
        Priority: business_id > sender_user_id > group_id > 'unknown'
        """
        return (
            message.business_id
            or message.sender_user_id
            or message.group_id
            or "unknown"
        )

    def _retrieve_historical_context(self, message: Message) -> HistoricalContext:
        """Retrieve prior messages from the same sender and their event outcomes.

        Steps:
          1. Derive sender_key (O(1)).
          2. Fetch pre-indexed SenderStats (O(1)).
          3. Fetch pre-indexed history list for (user, sender) (O(1)).
          4. Sort by recency; take top _MAX_HISTORY_ITEMS (O(k log k)).
          5. Attach the corresponding MessageEvent for each history item (O(k)).
          6. Build evidence_message_ids list (ids of items with events).

        Why this matters: the same message content (e.g. "pay maintenance")
        from a trusted admin should be treated differently than from a new
        number — the sender history tells us which is which.
        """
        uid        = message.user_id
        sender_key = self._derive_sender_key(message)
        stats      = self._store.get_sender_stats(uid, sender_key)
        hist_list  = self._store.get_history_for_sender(uid, sender_key)

        # Sort newest first, then cap
        sorted_hist = sorted(
            hist_list,
            key=lambda m: m.created_at or datetime.min,
            reverse=True,
        )[:_MAX_HISTORY_ITEMS]

        # Pair each history item with its event record
        events: list[Optional[MessageEvent]] = []
        for mh in sorted_hist:
            ev = self._store._bundle.get_event_for_message(uid, mh.message_id)
            events.append(ev)

        # Evidence IDs: history messages that have an event record
        evidence_ids = [
            mh.message_id
            for mh, ev in zip(sorted_hist, events)
            if ev is not None
        ]

        # Timestamps
        last_at = stats.last_seen_at if stats else None

        return HistoricalContext(
            sender_key=sender_key,
            sender_stats=stats,
            recent_messages=sorted_hist,
            recent_events=events,
            total_from_sender=stats.total_messages if stats else 0,
            total_opened=stats.total_opened if stats else 0,
            total_replied=stats.total_replied if stats else 0,
            total_dismissed=stats.total_dismissed if stats else 0,
            total_muted=stats.total_muted if stats else 0,
            total_reported=stats.total_reported if stats else 0,
            open_rate=stats.open_rate if stats else 0.0,
            dismiss_rate=stats.dismiss_rate if stats else 0.0,
            report_rate=stats.report_rate if stats else 0.0,
            is_sender_trusted=stats.is_trusted if stats else False,
            is_sender_unwanted=stats.is_unwanted if stats else False,
            weighted_engagement=stats.weighted_engagement if stats else 0.0,
            last_message_at=last_at,
            days_since_last_message=days_since(last_at),
            has_history=bool(hist_list),
            evidence_message_ids=evidence_ids,
        )


    def _retrieve_notification_load(
        self, message: Message
    ) -> NotificationLoadContext:
        """Retrieve recent notification volume for the receiving user.

        Steps:
          1. Fetch up to 7 most-recent daily summaries from the store (O(1)).
          2. Compute average sent and dismissed per day.
          3. Flag overloaded state if the user is receiving many notifications
             or dismissing at a high rate — used by the router to decide
             whether marginal messages should be digest/mute rather than notify.
        """
        uid       = message.user_id
        summaries = self._store.get_recent_daily_summaries(uid, n=7)
        latest    = self._store.get_latest_daily_summary(uid)

        avg_sent      = self._store.avg_daily_notifications(uid, n_days=7)
        avg_dismissed = self._store.avg_daily_dismissals(uid, n_days=7)
        dismiss_rate  = clamp(safe_ratio(avg_dismissed, avg_sent))
        is_overloaded = avg_sent >= 10.0 or dismiss_rate >= 0.5

        return NotificationLoadContext(
            latest_summary=latest,
            recent_summaries=summaries,
            avg_daily_sent_7d=avg_sent,
            avg_daily_dismissed_7d=avg_dismissed,
            dismissal_rate_7d=dismiss_rate,
            is_overloaded=is_overloaded,
        )

    def _retrieve_media_context(self, message: Message) -> MediaContext:
        """Resolve media file path for image or voice messages.

        Steps:
          1. Check media_type field.
          2. Look up ImageRecord or VoiceNoteRecord by media_id (O(1)).
          3. Resolve absolute file path from DATASET_DIR.

        OCR / ASR content is NOT populated here — that is the MediaAnalyzer's
        responsibility in a later pipeline stage.
        """
        from config import DATASET_DIR

        mt  = message.media_type or ""
        mid = message.media_id

        if not mt or not mid:
            return MediaContext(
                has_media=False, media_type="", media_id=None,
                file_path=None, image_record=None, voice_record=None,
            )

        image_rec: Optional[ImageRecord] = None
        voice_rec: Optional[VoiceNoteRecord] = None
        file_path: Optional[str] = None

        if mt == "image":
            image_rec = self._store.get_image(mid)
            if image_rec:
                file_path = str(DATASET_DIR / image_rec.file_path)
        elif mt == "voice":
            voice_rec = self._store.get_voice_note(mid)
            if voice_rec:
                file_path = str(DATASET_DIR / voice_rec.file_path)

        return MediaContext(
            has_media=True,
            media_type=mt,
            media_id=mid,
            file_path=file_path,
            image_record=image_rec,
            voice_record=voice_rec,
        )

    # ------------------------------------------------------------------
    # Batch convenience method
    # ------------------------------------------------------------------

    def retrieve_all(self, messages: list[Message]) -> list[MessageContext]:
        """Retrieve context for a list of messages, logging progress.

        Errors on individual messages are caught and logged; a minimal
        fallback context is NOT inserted — the message is skipped and a
        warning is emitted.  The caller should check len(result) == len(messages).

        Args:
            messages: List of :class:`~models.Message` objects to process.

        Returns:
            List of :class:`MessageContext` objects (may be shorter than input
            if any messages failed).
        """
        results: list[MessageContext] = []
        total = len(messages)
        for i, msg in enumerate(messages, start=1):
            try:
                ctx = self.retrieve(msg)
                results.append(ctx)
            except Exception:
                logger.error(
                    "Skipping message %s (%d/%d) due to retrieval error.",
                    msg.message_id, i, total,
                )
        logger.info(
            "Retrieval complete: %d/%d messages processed successfully.",
            len(results), total,
        )
        return results
