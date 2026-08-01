"""
feature_store.py
----------------
Pre-built, read-only index layer that wraps a DatasetBundle and exposes
every lookup the RetrievalEngine needs in O(1) average time.

Design rationale
~~~~~~~~~~~~~~~~
The DatasetBundle already holds typed-object dicts and lists built by
data_loader._build_typed_indices().  FeatureStore adds two things on top:

1. **Derived secondary indices** — e.g. for a given (user, sender) pair,
   how many times has the user dismissed or reported messages from that
   sender?  These can't be pre-computed in data_loader without it knowing
   about routing concerns.

2. **A single façade** — every downstream module (RetrievalEngine, future
   FeatureEngineer, ConfidenceCalibrator) imports ONE object instead of
   reaching into the bundle's raw dicts directly.  If the underlying storage
   changes, only this file changes.

All indices are built once in ``__init__`` and are immutable after that.
No method in this class filters a DataFrame at call-time.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from data_loader import DatasetBundle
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
from utils import parse_dnd_window, recency_weight, days_since

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Derived per-sender statistics (built inside FeatureStore)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SenderStats:
    """Aggregated behavioural statistics for one (user, sender_key) pair.

    ``sender_key`` is either a ``sender_user_id``, a ``business_id``, or a
    ``group_id`` — whichever is the logical "origin" of the messages.

    Attributes:
        total_messages:    Total historical messages from this sender to this user.
        total_opened:      Messages that were opened.
        total_replied:     Messages that were replied to.
        total_dismissed:   Notifications dismissed.
        total_muted:       Times the user muted after a message from this sender.
        total_reported:    Times the user reported a message from this sender.
        last_seen_at:      Timestamp of the most recent historical message.
        weighted_engagement: Recency-weighted engagement score in [0, 1].
    """

    total_messages: int = 0
    total_opened: int = 0
    total_replied: int = 0
    total_dismissed: int = 0
    total_muted: int = 0
    total_reported: int = 0
    last_seen_at: Optional[datetime] = None
    weighted_engagement: float = 0.0

    @property
    def open_rate(self) -> float:
        """Fraction of messages that were opened."""
        return self.total_opened / self.total_messages if self.total_messages else 0.0

    @property
    def reply_rate(self) -> float:
        """Fraction of messages that received a reply."""
        return self.total_replied / self.total_messages if self.total_messages else 0.0

    @property
    def dismiss_rate(self) -> float:
        """Fraction of notifications that were dismissed."""
        return self.total_dismissed / self.total_messages if self.total_messages else 0.0

    @property
    def report_rate(self) -> float:
        """Fraction of messages that were reported as spam/scam."""
        return self.total_reported / self.total_messages if self.total_messages else 0.0

    @property
    def is_trusted(self) -> bool:
        """Heuristic: sender is trusted when open_rate >= 0.5 and report_rate == 0."""
        return self.open_rate >= 0.5 and self.report_rate == 0.0

    @property
    def is_unwanted(self) -> bool:
        """Heuristic: sender is unwanted when dismiss_rate > 0.5 or any reports."""
        return self.dismiss_rate > 0.5 or self.total_reported > 0


# ---------------------------------------------------------------------------
# FeatureStore
# ---------------------------------------------------------------------------

class FeatureStore:
    """Immutable, O(1) lookup layer over a :class:`~data_loader.DatasetBundle`.

    Build once at startup via :meth:`from_bundle`; pass the instance to
    :class:`~retrieval.RetrievalEngine` and all future pipeline components.

    Index summary
    ~~~~~~~~~~~~~
    Primary lookups (inherited via bundle):
      • ``bundle.users``             : user_id → User
      • ``bundle.groups``            : group_id → Group
      • ``bundle.business_accounts`` : business_id → BusinessAccount
      • ``bundle.images``            : image_id → ImageRecord
      • ``bundle.voice_notes``       : voice_note_id → VoiceNoteRecord

    Derived indices built here:
      • ``_sender_stats``            : (user_id, sender_key) → SenderStats
      • ``_history_by_sender``       : (user_id, sender_key) → [MessageHistory]
      • ``_events_by_sender``        : (user_id, sender_key) → [MessageEvent]
      • ``_dnd_cache``               : user_id → parsed (start, end) tuple
      • ``_daily_load_cache``        : user_id → most-recent DailyNotificationSummary
    """

    def __init__(self, bundle: DatasetBundle) -> None:
        self._bundle = bundle

        # Derived indices — populated in _build_indices()
        self._sender_stats: dict[tuple[str, str], SenderStats] = {}
        self._history_by_sender: dict[tuple[str, str], list[MessageHistory]] = {}
        self._events_by_sender: dict[tuple[str, str], list[MessageEvent]] = {}
        self._dnd_cache: dict[str, Optional[tuple]] = {}
        self._daily_load_cache: dict[str, DailyNotificationSummary] = {}

        self._build_indices()

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @classmethod
    def from_bundle(cls, bundle: DatasetBundle) -> "FeatureStore":
        """Factory: construct a FeatureStore from a loaded DatasetBundle.

        Args:
            bundle: A fully populated bundle from
                    :func:`~data_loader.load_all_datasets`.

        Returns:
            A ready-to-use :class:`FeatureStore`.
        """
        logger.info("Building FeatureStore indices …")
        store = cls(bundle)
        logger.info(
            "FeatureStore ready — %d sender-stat pairs, %d users with DND config.",
            len(store._sender_stats),
            sum(1 for v in store._dnd_cache.values() if v is not None),
        )
        return store

    def _build_indices(self) -> None:
        """Populate every derived index in a single pass over the data."""
        self._build_dnd_cache()
        self._build_daily_load_cache()
        self._build_sender_indices()

    def _build_dnd_cache(self) -> None:
        """Parse DND window strings for every user once."""
        for uid, user in self._bundle.users.items():
            self._dnd_cache[uid] = parse_dnd_window(user.do_not_disturb_window)

    def _build_daily_load_cache(self) -> None:
        """Store the most-recent daily notification summary per user."""
        for uid, summaries in self._bundle.daily_summaries_by_user.items():
            if summaries:
                # Sort descending by date; take the most recent entry.
                latest = max(
                    (s for s in summaries if s.date is not None),
                    key=lambda s: s.date,  # type: ignore[arg-type]
                    default=None,
                )
                if latest:
                    self._daily_load_cache[uid] = latest

    def _sender_key(self, msg: MessageHistory) -> str:
        """Derive a canonical sender key from a historical message.

        Priority: business_id > sender_user_id > group_id > 'unknown'
        """
        return (
            msg.business_id
            or msg.sender_user_id
            or msg.group_id
            or "unknown"
        )

    def _build_sender_indices(self) -> None:
        """Build per-(user, sender) history lists, event lists, and stats."""
        # Step 1 — group history by (user, sender)
        raw: dict[tuple[str, str], list[MessageHistory]] = defaultdict(list)
        for uid, history in self._bundle.message_history_by_user.items():
            for mh in history:
                key = (uid, self._sender_key(mh))
                raw[key].append(mh)
        self._history_by_sender = dict(raw)

        # Step 2 — group events by (user, sender) using the message_id bridge
        # Build a quick message_id → sender_key map from history
        mid_to_sender: dict[str, str] = {}
        for mh_list in self._bundle.message_history_by_user.values():
            for mh in mh_list:
                mid_to_sender[mh.message_id] = self._sender_key(mh)

        ev_raw: dict[tuple[str, str], list[MessageEvent]] = defaultdict(list)
        for uid, events in self._bundle.message_events_by_user.items():
            for ev in events:
                sk = mid_to_sender.get(ev.message_id, "unknown")
                ev_raw[(uid, sk)].append(ev)
        self._events_by_sender = dict(ev_raw)

        # Step 3 — compute SenderStats for every (user, sender) pair
        all_keys = set(self._history_by_sender) | set(self._events_by_sender)
        now = datetime.utcnow()

        for (uid, sk) in all_keys:
            hist_list = self._history_by_sender.get((uid, sk), [])
            ev_list   = self._events_by_sender.get((uid, sk), [])

            # Event aggregation
            opened    = sum(1 for e in ev_list if e.message_opened)
            replied   = sum(1 for e in ev_list if e.message_replied)
            dismissed = sum(1 for e in ev_list if e.notification_dismissed)
            muted     = sum(1 for e in ev_list if e.muted_after_message)
            reported  = sum(1 for e in ev_list if e.message_reported)

            # Most-recent message timestamp
            dates = [mh.created_at for mh in hist_list if mh.created_at]
            last_seen = max(dates) if dates else None

            # Recency-weighted engagement: opened + replied within ≤10 min
            w_eng = 0.0
            for mh, ev in zip(hist_list, ev_list):
                if ev.message_opened:
                    age = days_since(mh.created_at, now)
                    w = recency_weight(age, half_life_days=30.0)
                    bonus = 1.5 if ev.message_replied else 1.0
                    w_eng += w * bonus
            # Normalise to [0, 1] — cap at total messages to avoid > 1
            total = max(len(hist_list), 1)
            w_eng = min(w_eng / total, 1.0)

            self._sender_stats[(uid, sk)] = SenderStats(
                total_messages=len(hist_list),
                total_opened=opened,
                total_replied=replied,
                total_dismissed=dismissed,
                total_muted=muted,
                total_reported=reported,
                last_seen_at=last_seen,
                weighted_engagement=w_eng,
            )

    # ------------------------------------------------------------------
    # Primary lookups (thin wrappers for a clean façade)
    # ------------------------------------------------------------------

    def get_user(self, user_id: str) -> Optional[User]:
        """Return a User by ID, or None for unknown users."""
        return self._bundle.users.get(user_id)

    def get_group(self, group_id: Optional[str]) -> Optional[Group]:
        """Return a Group by ID, or None."""
        return self._bundle.groups.get(group_id) if group_id else None

    def get_business(self, business_id: Optional[str]) -> Optional[BusinessAccount]:
        """Return a BusinessAccount by ID, or None."""
        return self._bundle.business_accounts.get(business_id) if business_id else None

    def get_image(self, image_id: Optional[str]) -> Optional[ImageRecord]:
        """Return an ImageRecord by ID, or None."""
        return self._bundle.images.get(image_id) if image_id else None

    def get_voice_note(self, voice_note_id: Optional[str]) -> Optional[VoiceNoteRecord]:
        """Return a VoiceNoteRecord by ID, or None."""
        return self._bundle.voice_notes.get(voice_note_id) if voice_note_id else None

    def get_group_membership(
        self, user_id: str, group_id: str
    ) -> Optional[GroupMember]:
        """Return GroupMember record for a user/group pair, or None."""
        return self._bundle.get_group_membership(user_id, group_id)

    def get_user_business_history(
        self, user_id: str, business_id: str
    ) -> Optional[UserBusinessHistory]:
        """Return UserBusinessHistory for a user/business pair, or None."""
        return self._bundle.get_user_business_history(user_id, business_id)

    # ------------------------------------------------------------------
    # Derived index lookups
    # ------------------------------------------------------------------

    def get_sender_stats(
        self, user_id: str, sender_key: str
    ) -> Optional[SenderStats]:
        """Return pre-computed SenderStats for a (user, sender) pair.

        Args:
            user_id:    The receiving user.
            sender_key: A business_id, sender_user_id, or group_id.

        Returns:
            :class:`SenderStats` or ``None`` if no history exists for this pair.
        """
        return self._sender_stats.get((user_id, sender_key))

    def get_history_for_sender(
        self, user_id: str, sender_key: str
    ) -> list[MessageHistory]:
        """Return all historical messages from *sender_key* to *user_id*.

        Returns an empty list when no history exists.
        """
        return self._history_by_sender.get((user_id, sender_key), [])

    def get_events_for_sender(
        self, user_id: str, sender_key: str
    ) -> list[MessageEvent]:
        """Return all message events for messages from *sender_key* to *user_id*.

        Returns an empty list when no events exist.
        """
        return self._events_by_sender.get((user_id, sender_key), [])

    def get_all_user_history(self, user_id: str) -> list[MessageHistory]:
        """Return every historical message for *user_id*, across all senders."""
        return self._bundle.get_history_for_user(user_id)

    def get_all_user_events(self, user_id: str) -> list[MessageEvent]:
        """Return every recorded event for *user_id*, across all messages."""
        return self._bundle.get_events_for_user(user_id)

    def get_dnd_window(self, user_id: str) -> Optional[tuple]:
        """Return the parsed (start_time, end_time) DND tuple for *user_id*.

        Returns ``None`` if the user has no DND configuration or it
        could not be parsed.
        """
        return self._dnd_cache.get(user_id)

    def get_latest_daily_summary(
        self, user_id: str
    ) -> Optional[DailyNotificationSummary]:
        """Return the most-recent daily notification summary for *user_id*.

        Returns ``None`` if no summary exists.
        """
        return self._daily_load_cache.get(user_id)

    def get_recent_daily_summaries(
        self, user_id: str, n: int = 7
    ) -> list[DailyNotificationSummary]:
        """Return up to *n* most-recent daily summaries for *user_id*.

        Sorted from most-recent to oldest.

        Args:
            user_id: The user to look up.
            n:       Maximum number of days to return.  Default 7.

        Returns:
            List of :class:`~models.DailyNotificationSummary`, may be empty.
        """
        summaries = self._bundle.daily_summaries_by_user.get(user_id, [])
        dated = [s for s in summaries if s.date is not None]
        dated.sort(key=lambda s: s.date, reverse=True)  # type: ignore[arg-type]
        return dated[:n]

    # ------------------------------------------------------------------
    # Aggregate helpers
    # ------------------------------------------------------------------

    def avg_daily_notifications(self, user_id: str, n_days: int = 7) -> float:
        """Return the average daily notification count over the last *n_days*.

        Args:
            user_id: The user to look up.
            n_days:  Window size in days.

        Returns:
            Float average, or 0.0 if no data.
        """
        summaries = self.get_recent_daily_summaries(user_id, n=n_days)
        if not summaries:
            return 0.0
        return sum(s.notifications_sent for s in summaries) / len(summaries)

    def avg_daily_dismissals(self, user_id: str, n_days: int = 7) -> float:
        """Return the average daily dismissal count over the last *n_days*."""
        summaries = self.get_recent_daily_summaries(user_id, n=n_days)
        if not summaries:
            return 0.0
        return sum(s.notifications_dismissed for s in summaries) / len(summaries)
