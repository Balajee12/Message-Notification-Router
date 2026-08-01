"""
models.py
---------
Typed dataclasses representing every core domain entity in the routing system.

Design principles:
  - Each class maps 1-to-1 with a dataset table row (or a derived row).
  - All fields carry explicit types so downstream code gets IDE completion
    and static analysis catches type mismatches early.
  - ``Optional`` is used for fields that are genuinely nullable in the CSV
    (e.g. group_id on a personal message, media_id on a text message).
  - ``frozen=True`` makes instances hashable and prevents accidental mutation
    after construction; if mutable state is needed later, remove this flag
    on the specific class rather than everywhere.
  - Factory helpers (``from_row``) live on each class so the data_loader
    never contains domain logic and models never contain I/O logic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_datetime(value: str | float | None) -> Optional[datetime]:
    """Parse a datetime string from a CSV cell, returning None on failure.

    Handles common formats: ``YYYY-MM-DD HH:MM`` and ``YYYY-MM-DD HH:MM:SS``.
    Returns ``None`` for NaN (float) or empty string values.
    """
    if not value or (isinstance(value, float)):  # NaN comes in as float
        return None
    try:
        raw = str(value).strip()
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
            try:
                return datetime.strptime(raw, fmt)
            except ValueError:
                continue
    except Exception:
        pass
    return None


def _str_or_none(value: object) -> Optional[str]:
    """Return stripped string or None for empty/NaN cells."""
    if value is None:
        return None
    s = str(value).strip()
    return s if s and s.lower() != "nan" else None


def _int_or_zero(value: object) -> int:
    """Return integer or 0 for missing/non-numeric cells."""
    try:
        return int(float(str(value)))
    except (ValueError, TypeError):
        return 0


def _float_or_none(value: object) -> Optional[float]:
    """Return float or None for missing/non-numeric cells."""
    try:
        return float(str(value))
    except (ValueError, TypeError):
        return None


def _bool_flag(value: object) -> bool:
    """Interpret 1/0/'1'/'0'/'true'/'false' as bool; default False."""
    if isinstance(value, bool):
        return value
    try:
        return bool(int(float(str(value))))
    except (ValueError, TypeError):
        return False


# ---------------------------------------------------------------------------
# Message  (incoming — from messages.csv)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Message:
    """One incoming message that the router must classify.

    Attributes:
        message_id:        Unique ID for this message.
        user_id:           Receiving user.
        conversation_type: ``personal``, ``group``, or ``business``.
        group_id:          Present only when conversation_type == 'group'.
        business_id:       Present only when conversation_type == 'business'.
        sender_user_id:    Present for personal and group messages.
        created_at:        Timestamp the message was created.
        message_text:      Textual content (empty for pure-media messages).
        media_type:        ``image``, ``voice``, or empty string.
        media_id:          ID linking to images.csv or voice_notes.csv.
        forwarded_count:   Number of times the message has been forwarded.
    """

    message_id: str
    user_id: str
    conversation_type: str
    group_id: Optional[str]
    business_id: Optional[str]
    sender_user_id: Optional[str]
    created_at: Optional[datetime]
    message_text: str
    media_type: str
    media_id: Optional[str]
    forwarded_count: int

    @classmethod
    def from_row(cls, row: dict[str, object]) -> "Message":
        """Construct a Message from a pandas row dict.

        Args:
            row: A single row from messages.csv as a plain dict.

        Returns:
            A fully populated :class:`Message` instance.
        """
        return cls(
            message_id=str(row["message_id"]).strip(),
            user_id=str(row["user_id"]).strip(),
            conversation_type=str(row.get("conversation_type", "")).strip(),
            group_id=_str_or_none(row.get("group_id")),
            business_id=_str_or_none(row.get("business_id")),
            sender_user_id=_str_or_none(row.get("sender_user_id")),
            created_at=_parse_datetime(row.get("created_at")),
            message_text=str(row.get("message_text") or "").strip(),
            media_type=str(row.get("media_type") or "").strip(),
            media_id=_str_or_none(row.get("media_id")),
            forwarded_count=_int_or_zero(row.get("forwarded_count", 0)),
        )


# ---------------------------------------------------------------------------
# User  (from users.csv)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class User:
    """Notification behavior profile for a single receiving user.

    Attributes:
        user_id:                   Unique user identifier.
        do_not_disturb_window:     Raw string e.g. ``"22:00-07:00"``.
        messages_opened_30d:       Messages opened in the last 30 days.
        messages_replied_30d:      Messages replied to in the last 30 days.
        notifications_dismissed_30d: Notifications dismissed in 30 days.
        messages_reported_30d:     Messages reported as spam/scam in 30 days.
    """

    user_id: str
    do_not_disturb_window: str
    messages_opened_30d: int
    messages_replied_30d: int
    notifications_dismissed_30d: int
    messages_reported_30d: int

    @classmethod
    def from_row(cls, row: dict[str, object]) -> "User":
        """Construct a User from a users.csv row dict."""
        return cls(
            user_id=str(row["user_id"]).strip(),
            do_not_disturb_window=str(row.get("do_not_disturb_window", "")).strip(),
            messages_opened_30d=_int_or_zero(row.get("messages_opened_30d", 0)),
            messages_replied_30d=_int_or_zero(row.get("messages_replied_30d", 0)),
            notifications_dismissed_30d=_int_or_zero(
                row.get("notifications_dismissed_30d", 0)
            ),
            messages_reported_30d=_int_or_zero(row.get("messages_reported_30d", 0)),
        )


# ---------------------------------------------------------------------------
# Group  (from groups.csv)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Group:
    """Metadata about a WhatsApp group chat.

    Attributes:
        group_id:     Unique group identifier.
        group_name:   Human-readable group name.
        group_type:   Category (``family``, ``society``, ``coworker``, etc.).
        member_count: Current number of members.
        admin_count:  Number of admins in the group.
        created_at:   When the group was created.
        messages_30d: Total messages sent in this group in the last 30 days.
    """

    group_id: str
    group_name: str
    group_type: str
    member_count: int
    admin_count: int
    created_at: Optional[datetime]
    messages_30d: int

    @classmethod
    def from_row(cls, row: dict[str, object]) -> "Group":
        """Construct a Group from a groups.csv row dict."""
        return cls(
            group_id=str(row["group_id"]).strip(),
            group_name=str(row.get("group_name", "")).strip(),
            group_type=str(row.get("group_type", "")).strip(),
            member_count=_int_or_zero(row.get("member_count", 0)),
            admin_count=_int_or_zero(row.get("admin_count", 0)),
            created_at=_parse_datetime(row.get("created_at")),
            messages_30d=_int_or_zero(row.get("messages_30d", 0)),
        )


# ---------------------------------------------------------------------------
# GroupMember  (from group_members.csv)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GroupMember:
    """A user's membership record within a specific group.

    Attributes:
        group_id:                  The group this record belongs to.
        user_id:                   The member user.
        role:                      ``member`` or ``admin``.
        joined_at:                 When the user joined.
        messages_sent_30d:         Messages this user sent in the group.
        messages_read_30d:         Messages this user read in the group.
        replies_sent_30d:          Replies sent in the group.
        notifications_dismissed_30d: Group notifications dismissed.
        group_muted_by_user:       Whether the user has muted this group.
    """

    group_id: str
    user_id: str
    role: str
    joined_at: Optional[datetime]
    messages_sent_30d: int
    messages_read_30d: int
    replies_sent_30d: int
    notifications_dismissed_30d: int
    group_muted_by_user: bool

    @classmethod
    def from_row(cls, row: dict[str, object]) -> "GroupMember":
        """Construct a GroupMember from a group_members.csv row dict."""
        return cls(
            group_id=str(row["group_id"]).strip(),
            user_id=str(row["user_id"]).strip(),
            role=str(row.get("role", "member")).strip(),
            joined_at=_parse_datetime(row.get("joined_at")),
            messages_sent_30d=_int_or_zero(row.get("messages_sent_30d", 0)),
            messages_read_30d=_int_or_zero(row.get("messages_read_30d", 0)),
            replies_sent_30d=_int_or_zero(row.get("replies_sent_30d", 0)),
            notifications_dismissed_30d=_int_or_zero(
                row.get("notifications_dismissed_30d", 0)
            ),
            group_muted_by_user=_bool_flag(row.get("group_muted_by_user", 0)),
        )


# ---------------------------------------------------------------------------
# BusinessAccount  (from business_accounts.csv)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BusinessAccount:
    """Metadata and trust signals for a business sender.

    Attributes:
        business_id:               Unique business identifier.
        display_name:              Name shown to users.
        brand_name:                Official brand name.
        category:                  Business category (e.g. ``bank``, ``ecommerce``).
        verified:                  Whether the account is officially verified.
        official_domain:           The brand's known legitimate domain.
        domain_used_by_sender:     Domain actually used in this sender's messages.
        account_age_days:          Age of the business account in days.
        messages_sent_30d:         Messages sent to all users in 30 days.
        user_reports_30d:          User reports against this account in 30 days.
        domain_used_by_sender_age_days: Age of the sender's domain in days.
    """

    business_id: str
    display_name: str
    brand_name: str
    category: str
    verified: bool
    official_domain: str
    domain_used_by_sender: str
    account_age_days: int
    messages_sent_30d: int
    user_reports_30d: int
    domain_used_by_sender_age_days: int

    @property
    def domain_matches(self) -> bool:
        """True when the sender domain matches the official domain."""
        od = self.official_domain.strip().lower()
        sd = self.domain_used_by_sender.strip().lower()
        return bool(od and sd and od == sd)

    @property
    def is_suspicious(self) -> bool:
        """Heuristic: unverified account, young domain, or many reports."""
        return (
            not self.verified
            or self.domain_used_by_sender_age_days < 60
            or self.user_reports_30d >= 20
            or (not self.domain_matches and self.domain_used_by_sender_age_days < 180)
        )

    @classmethod
    def from_row(cls, row: dict[str, object]) -> "BusinessAccount":
        """Construct a BusinessAccount from a business_accounts.csv row dict."""
        return cls(
            business_id=str(row["business_id"]).strip(),
            display_name=str(row.get("display_name", "")).strip(),
            brand_name=str(row.get("brand_name", "")).strip(),
            category=str(row.get("category", "")).strip(),
            verified=_bool_flag(row.get("verified", 0)),
            official_domain=str(row.get("official_domain") or "").strip(),
            domain_used_by_sender=str(row.get("domain_used_by_sender") or "").strip(),
            account_age_days=_int_or_zero(row.get("account_age_days", 0)),
            messages_sent_30d=_int_or_zero(row.get("messages_sent_30d", 0)),
            user_reports_30d=_int_or_zero(row.get("user_reports_30d", 0)),
            domain_used_by_sender_age_days=_int_or_zero(
                row.get("domain_used_by_sender_age_days", 0)
            ),
        )


# ---------------------------------------------------------------------------
# UserBusinessHistory  (from user_business_history.csv)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class UserBusinessHistory:
    """A user's prior relationship with a specific business account.

    Attributes:
        user_id:               The user.
        business_id:           The business.
        why_user_knows_account: Textual reason (e.g. ``active_bank_account``).
        last_activity_at:      Most recent activity timestamp.
        allows_promotions:     Whether the user has opted into promotions.
        promotions_opted_out_at: When the user opted out (if applicable).
        activity_count_180d:   Number of interactions in the last 180 days.
        messages_opened_30d:   Business messages opened in 30 days.
        messages_dismissed_30d: Business messages dismissed in 30 days.
        messages_replied_30d:  Business messages replied to in 30 days.
        last_reply_at:         Timestamp of the most recent reply.
    """

    user_id: str
    business_id: str
    why_user_knows_account: str
    last_activity_at: Optional[datetime]
    allows_promotions: bool
    promotions_opted_out_at: Optional[datetime]
    activity_count_180d: int
    messages_opened_30d: int
    messages_dismissed_30d: int
    messages_replied_30d: int
    last_reply_at: Optional[datetime]

    @property
    def has_opted_out(self) -> bool:
        """True when the user has explicitly opted out of promotions."""
        return self.promotions_opted_out_at is not None and not self.allows_promotions

    @classmethod
    def from_row(cls, row: dict[str, object]) -> "UserBusinessHistory":
        """Construct from a user_business_history.csv row dict."""
        return cls(
            user_id=str(row["user_id"]).strip(),
            business_id=str(row["business_id"]).strip(),
            why_user_knows_account=str(row.get("why_user_knows_account", "")).strip(),
            last_activity_at=_parse_datetime(row.get("last_activity_at")),
            allows_promotions=_bool_flag(row.get("allows_promotions", 0)),
            promotions_opted_out_at=_parse_datetime(row.get("promotions_opted_out_at")),
            activity_count_180d=_int_or_zero(row.get("activity_count_180d", 0)),
            messages_opened_30d=_int_or_zero(row.get("messages_opened_30d", 0)),
            messages_dismissed_30d=_int_or_zero(row.get("messages_dismissed_30d", 0)),
            messages_replied_30d=_int_or_zero(row.get("messages_replied_30d", 0)),
            last_reply_at=_parse_datetime(row.get("last_reply_at")),
        )


# ---------------------------------------------------------------------------
# MessageHistory  (from message_history.csv)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MessageHistory:
    """A historical message previously received by a user.

    Structurally identical to :class:`Message` but sourced from
    message_history.csv.  Kept as a separate class so type checkers can
    distinguish incoming messages (to be classified) from historical
    evidence (used as context).
    """

    message_id: str
    user_id: str
    conversation_type: str
    group_id: Optional[str]
    business_id: Optional[str]
    sender_user_id: Optional[str]
    created_at: Optional[datetime]
    message_text: str
    media_type: str
    media_id: Optional[str]
    forwarded_count: int

    @classmethod
    def from_row(cls, row: dict[str, object]) -> "MessageHistory":
        """Construct from a message_history.csv row dict."""
        return cls(
            message_id=str(row["message_id"]).strip(),
            user_id=str(row["user_id"]).strip(),
            conversation_type=str(row.get("conversation_type", "")).strip(),
            group_id=_str_or_none(row.get("group_id")),
            business_id=_str_or_none(row.get("business_id")),
            sender_user_id=_str_or_none(row.get("sender_user_id")),
            created_at=_parse_datetime(row.get("created_at")),
            message_text=str(row.get("message_text") or "").strip(),
            media_type=str(row.get("media_type") or "").strip(),
            media_id=_str_or_none(row.get("media_id")),
            forwarded_count=_int_or_zero(row.get("forwarded_count", 0)),
        )


# ---------------------------------------------------------------------------
# MessageEvent  (from message_events.csv)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MessageEvent:
    """A user's recorded interaction with a historical message.

    Attributes:
        user_id:               The user who interacted.
        message_id:            The historical message that was interacted with.
        message_opened:        Whether the message was opened.
        message_replied:       Whether the user replied.
        reaction_time_minutes: Minutes between receipt and first interaction
                               (None if never opened).
        notification_dismissed: Whether the notification was dismissed.
        muted_after_message:   Whether the user muted the conversation after
                               this message.
        message_reported:      Whether the user reported this message.
    """

    user_id: str
    message_id: str
    message_opened: bool
    message_replied: bool
    reaction_time_minutes: Optional[float]
    notification_dismissed: bool
    muted_after_message: bool
    message_reported: bool

    @property
    def is_negative_signal(self) -> bool:
        """True if the event indicates the user did not want this message."""
        return (
            self.notification_dismissed
            or self.muted_after_message
            or self.message_reported
        )

    @property
    def is_positive_signal(self) -> bool:
        """True if the event indicates the user engaged with this message."""
        return self.message_opened and (
            self.message_replied
            or (
                self.reaction_time_minutes is not None
                and self.reaction_time_minutes <= 10
            )
        )

    @classmethod
    def from_row(cls, row: dict[str, object]) -> "MessageEvent":
        """Construct from a message_events.csv row dict."""
        return cls(
            user_id=str(row["user_id"]).strip(),
            message_id=str(row["message_id"]).strip(),
            message_opened=_bool_flag(row.get("message_opened", 0)),
            message_replied=_bool_flag(row.get("message_replied", 0)),
            reaction_time_minutes=_float_or_none(row.get("reaction_time_minutes")),
            notification_dismissed=_bool_flag(row.get("notification_dismissed", 0)),
            muted_after_message=_bool_flag(row.get("muted_after_message", 0)),
            message_reported=_bool_flag(row.get("message_reported", 0)),
        )


# ---------------------------------------------------------------------------
# ImageRecord  (from images.csv)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ImageRecord:
    """Metadata linking an image ID to its file path.

    Attributes:
        image_id:  Unique identifier (e.g. ``img_001``).
        file_path: Path relative to ``dataset/`` (e.g. ``media/images/img_001.jpg``).
    """

    image_id: str
    file_path: str

    @classmethod
    def from_row(cls, row: dict[str, object]) -> "ImageRecord":
        """Construct from an images.csv row dict."""
        return cls(
            image_id=str(row["image_id"]).strip(),
            file_path=str(row.get("file_path", "")).strip(),
        )


# ---------------------------------------------------------------------------
# VoiceNoteRecord  (from voice_notes.csv)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class VoiceNoteRecord:
    """Metadata linking a voice note ID to its file path.

    Attributes:
        voice_note_id: Unique identifier (e.g. ``vn_001``).
        file_path:     Path relative to ``dataset/`` (e.g. ``media/audio/vn_001.mp3``).
    """

    voice_note_id: str
    file_path: str

    @classmethod
    def from_row(cls, row: dict[str, object]) -> "VoiceNoteRecord":
        """Construct from a voice_notes.csv row dict."""
        return cls(
            voice_note_id=str(row["voice_note_id"]).strip(),
            file_path=str(row.get("file_path", "")).strip(),
        )


# ---------------------------------------------------------------------------
# DailyNotificationSummary  (from daily_notification_summary.csv)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DailyNotificationSummary:
    """Aggregated daily notification load for a user.

    Attributes:
        user_id:                 The user.
        date:                    The calendar date.
        notifications_sent:      Total notifications sent on this date.
        notifications_dismissed: Notifications dismissed on this date.
    """

    user_id: str
    date: Optional[datetime]
    notifications_sent: int
    notifications_dismissed: int

    @classmethod
    def from_row(cls, row: dict[str, object]) -> "DailyNotificationSummary":
        """Construct from a daily_notification_summary.csv row dict."""
        return cls(
            user_id=str(row["user_id"]).strip(),
            date=_parse_datetime(row.get("date")),
            notifications_sent=_int_or_zero(row.get("notifications_sent", 0)),
            notifications_dismissed=_int_or_zero(row.get("notifications_dismissed", 0)),
        )


# ---------------------------------------------------------------------------
# RoutingResult  (output record written by the output writer)
# ---------------------------------------------------------------------------

@dataclass
class RoutingResult:
    """The routing decision produced for a single incoming message.

    This is the only mutable dataclass; fields are filled incrementally
    by the decision pipeline before being handed to the output writer.

    Attributes:
        message_id:          Echoes the input message ID.
        action:              One of ``notify``, ``digest``, ``mute``.
        message_type:        One of the 11 allowed message type values.
        reason:              Human-readable explanation (1–2 sentences).
        confidence:          Float in [0.0, 1.0].
        evidence_message_ids: Semicolon-separated history IDs or ``"none"``.
    """

    message_id: str
    action: str = "digest"
    message_type: str = "unknown"
    reason: str = ""
    confidence: float = 0.5
    evidence_message_ids: str = "none"
