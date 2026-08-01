"""
data_loader.py
--------------
Generic, validated CSV loader for the notification router dataset.

Responsibilities:
  - Load every dataset file into a pandas DataFrame.
  - Validate that all required files exist on disk.
  - Validate that each DataFrame contains its required columns.
  - Expose a single high-level function (``load_all_datasets``) that returns
    a typed ``DatasetBundle`` containing every table, plus convenience
    index structures that downstream components can query in O(1).
  - Never contain routing logic or domain decisions.

All validation failures raise :class:`DataValidationError` so callers can
distinguish dataset errors from programming errors.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pandas as pd

from config import (
    DATASET_FILES,
    REQUIRED_COLUMNS,
    DATASET_DIR,
)
from models import (
    BusinessAccount,
    DailyNotificationSummary,
    Group,
    GroupMember,
    ImageRecord,
    Message,
    MessageEvent,
    MessageHistory,
    RoutingResult,
    User,
    UserBusinessHistory,
    VoiceNoteRecord,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Custom Exception
# ---------------------------------------------------------------------------

class DataValidationError(Exception):
    """Raised when a dataset file is missing, unreadable, or has wrong columns."""


# ---------------------------------------------------------------------------
# Low-level CSV loader
# ---------------------------------------------------------------------------

def load_csv(
    path: Path,
    required_columns: Optional[list[str]] = None,
    *,
    dataset_name: str = "",
) -> pd.DataFrame:
    """Load a single CSV file into a pandas DataFrame with validation.

    Args:
        path:             Absolute path to the CSV file.
        required_columns: Column names that must be present in the file.
                          Pass ``None`` or ``[]`` to skip column validation.
        dataset_name:     Human-readable label used in error messages.

    Returns:
        A :class:`pandas.DataFrame` with NaN values preserved (not filled).

    Raises:
        DataValidationError: If the file is missing or required columns are absent.
        DataValidationError: If the file cannot be parsed as CSV.
    """
    label = dataset_name or path.name

    # --- File existence check ---
    if not path.exists():
        raise DataValidationError(
            f"[{label}] File not found: {path}"
        )
    if not path.is_file():
        raise DataValidationError(
            f"[{label}] Path exists but is not a file: {path}"
        )

    # --- Parse CSV ---
    try:
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
    except Exception as exc:
        raise DataValidationError(
            f"[{label}] Failed to parse CSV: {exc}"
        ) from exc

    logger.debug("[%s] Loaded %d rows × %d columns from %s", label, len(df), len(df.columns), path)

    # --- Column validation ---
    if required_columns:
        missing = [c for c in required_columns if c not in df.columns]
        if missing:
            raise DataValidationError(
                f"[{label}] Missing required columns: {missing}. "
                f"Found: {list(df.columns)}"
            )

    return df


def validate_all_files_exist(files: dict[str, Path]) -> None:
    """Verify that every file in ``files`` exists on disk.

    Args:
        files: Mapping of logical name to file path.

    Raises:
        DataValidationError: Lists all missing files in a single error message.
    """
    missing = [str(p) for name, p in files.items() if not p.exists()]
    if missing:
        raise DataValidationError(
            "The following dataset files are missing:\n" + "\n".join(f"  {m}" for m in missing)
        )


# ---------------------------------------------------------------------------
# DatasetBundle — typed container for all loaded tables
# ---------------------------------------------------------------------------

@dataclass
class DatasetBundle:
    """All loaded dataset tables plus pre-built lookup indices.

    The raw DataFrames are kept for bulk operations (e.g. building embedding
    indices).  The typed-object dicts are used for per-message context
    assembly where strong types are needed.

    Attributes:
        messages_df:                Raw messages DataFrame.
        users_df:                   Raw users DataFrame.
        groups_df:                  Raw groups DataFrame.
        group_members_df:           Raw group_members DataFrame.
        business_accounts_df:       Raw business_accounts DataFrame.
        user_business_history_df:   Raw user_business_history DataFrame.
        message_history_df:         Raw message_history DataFrame.
        message_events_df:          Raw message_events DataFrame.
        images_df:                  Raw images DataFrame.
        voice_notes_df:             Raw voice_notes DataFrame.
        daily_notification_summary_df: Raw daily_notification_summary DataFrame.

        messages:           Typed Message objects keyed by message_id.
        users:              Typed User objects keyed by user_id.
        groups:             Typed Group objects keyed by group_id.
        business_accounts:  Typed BusinessAccount objects keyed by business_id.
        images:             Typed ImageRecord objects keyed by image_id.
        voice_notes:        Typed VoiceNoteRecord objects keyed by voice_note_id.

        group_members_by_group:   GroupMember lists keyed by group_id.
        group_members_by_user:    GroupMember lists keyed by user_id.
        user_business_history:    UserBusinessHistory lists keyed by (user_id, business_id).
        message_history_by_user:  MessageHistory lists keyed by user_id.
        message_events_by_message: MessageEvent objects keyed by (user_id, message_id).
        message_events_by_user:   MessageEvent lists keyed by user_id.
        daily_summaries_by_user:  DailyNotificationSummary lists keyed by user_id.
    """

    # --- Raw DataFrames ---
    messages_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    users_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    groups_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    group_members_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    business_accounts_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    user_business_history_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    message_history_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    message_events_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    images_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    voice_notes_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    daily_notification_summary_df: pd.DataFrame = field(default_factory=pd.DataFrame)

    # --- Typed primary-key lookups (built after load) ---
    messages: dict[str, Message] = field(default_factory=dict)
    users: dict[str, User] = field(default_factory=dict)
    groups: dict[str, Group] = field(default_factory=dict)
    business_accounts: dict[str, BusinessAccount] = field(default_factory=dict)
    images: dict[str, ImageRecord] = field(default_factory=dict)
    voice_notes: dict[str, VoiceNoteRecord] = field(default_factory=dict)

    # --- Typed relationship indices (built after load) ---
    group_members_by_group: dict[str, list[GroupMember]] = field(default_factory=dict)
    group_members_by_user: dict[str, list[GroupMember]] = field(default_factory=dict)
    user_business_history: dict[tuple[str, str], UserBusinessHistory] = field(default_factory=dict)
    message_history_by_user: dict[str, list[MessageHistory]] = field(default_factory=dict)
    message_events_by_message: dict[tuple[str, str], MessageEvent] = field(default_factory=dict)
    message_events_by_user: dict[str, list[MessageEvent]] = field(default_factory=dict)
    daily_summaries_by_user: dict[str, list[DailyNotificationSummary]] = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Convenience accessors
    # ------------------------------------------------------------------

    def get_user(self, user_id: str) -> Optional[User]:
        """Return a User by ID, or None if not found (cold-start safe)."""
        return self.users.get(user_id)

    def get_group(self, group_id: Optional[str]) -> Optional[Group]:
        """Return a Group by ID, or None."""
        if not group_id:
            return None
        return self.groups.get(group_id)

    def get_business(self, business_id: Optional[str]) -> Optional[BusinessAccount]:
        """Return a BusinessAccount by ID, or None."""
        if not business_id:
            return None
        return self.business_accounts.get(business_id)

    def get_group_membership(
        self, user_id: str, group_id: str
    ) -> Optional[GroupMember]:
        """Return the GroupMember record for a specific user/group pair, or None."""
        for gm in self.group_members_by_group.get(group_id, []):
            if gm.user_id == user_id:
                return gm
        return None

    def get_user_business_history(
        self, user_id: str, business_id: str
    ) -> Optional[UserBusinessHistory]:
        """Return UserBusinessHistory for a user/business pair, or None."""
        return self.user_business_history.get((user_id, business_id))

    def get_history_for_user(self, user_id: str) -> list[MessageHistory]:
        """Return all historical messages for a user (empty list if none)."""
        return self.message_history_by_user.get(user_id, [])

    def get_event_for_message(
        self, user_id: str, message_id: str
    ) -> Optional[MessageEvent]:
        """Return the MessageEvent for a specific user/message pair, or None."""
        return self.message_events_by_message.get((user_id, message_id))

    def get_events_for_user(self, user_id: str) -> list[MessageEvent]:
        """Return all recorded events for a user (empty list if none)."""
        return self.message_events_by_user.get(user_id, [])

    def get_image(self, media_id: Optional[str]) -> Optional[ImageRecord]:
        """Return an ImageRecord by media_id, or None."""
        if not media_id:
            return None
        return self.images.get(media_id)

    def get_voice_note(self, media_id: Optional[str]) -> Optional[VoiceNoteRecord]:
        """Return a VoiceNoteRecord by media_id, or None."""
        if not media_id:
            return None
        return self.voice_notes.get(media_id)


# ---------------------------------------------------------------------------
# Index builders
# ---------------------------------------------------------------------------

def _build_typed_indices(bundle: DatasetBundle) -> None:
    """Populate all typed-object dicts and relationship indices on ``bundle``.

    Mutates ``bundle`` in place.  Called once by :func:`load_all_datasets`.
    """
    logger.debug("Building typed object indices …")

    # Messages
    for _, row in bundle.messages_df.iterrows():
        m = Message.from_row(row.to_dict())
        bundle.messages[m.message_id] = m

    # Users
    for _, row in bundle.users_df.iterrows():
        u = User.from_row(row.to_dict())
        bundle.users[u.user_id] = u

    # Groups
    for _, row in bundle.groups_df.iterrows():
        g = Group.from_row(row.to_dict())
        bundle.groups[g.group_id] = g

    # Group Members
    for _, row in bundle.group_members_df.iterrows():
        gm = GroupMember.from_row(row.to_dict())
        bundle.group_members_by_group.setdefault(gm.group_id, []).append(gm)
        bundle.group_members_by_user.setdefault(gm.user_id, []).append(gm)

    # Business Accounts
    for _, row in bundle.business_accounts_df.iterrows():
        ba = BusinessAccount.from_row(row.to_dict())
        bundle.business_accounts[ba.business_id] = ba

    # User Business History
    for _, row in bundle.user_business_history_df.iterrows():
        ubh = UserBusinessHistory.from_row(row.to_dict())
        bundle.user_business_history[(ubh.user_id, ubh.business_id)] = ubh

    # Message History
    for _, row in bundle.message_history_df.iterrows():
        mh = MessageHistory.from_row(row.to_dict())
        bundle.message_history_by_user.setdefault(mh.user_id, []).append(mh)

    # Message Events
    for _, row in bundle.message_events_df.iterrows():
        me = MessageEvent.from_row(row.to_dict())
        bundle.message_events_by_message[(me.user_id, me.message_id)] = me
        bundle.message_events_by_user.setdefault(me.user_id, []).append(me)

    # Images
    for _, row in bundle.images_df.iterrows():
        ir = ImageRecord.from_row(row.to_dict())
        bundle.images[ir.image_id] = ir

    # Voice Notes
    for _, row in bundle.voice_notes_df.iterrows():
        vn = VoiceNoteRecord.from_row(row.to_dict())
        bundle.voice_notes[vn.voice_note_id] = vn

    # Daily Notification Summaries
    for _, row in bundle.daily_notification_summary_df.iterrows():
        dns = DailyNotificationSummary.from_row(row.to_dict())
        bundle.daily_summaries_by_user.setdefault(dns.user_id, []).append(dns)

    logger.debug(
        "Index build complete. messages=%d  users=%d  groups=%d  businesses=%d  "
        "history_users=%d  event_pairs=%d",
        len(bundle.messages),
        len(bundle.users),
        len(bundle.groups),
        len(bundle.business_accounts),
        len(bundle.message_history_by_user),
        len(bundle.message_events_by_message),
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_all_datasets(
    dataset_files: Optional[dict[str, Path]] = None,
    required_columns: Optional[dict[str, list[str]]] = None,
) -> DatasetBundle:
    """Load, validate, and index every dataset file.

    This is the single entry point for the data layer.  Call it once at
    application startup and pass the returned :class:`DatasetBundle` to
    every downstream component.

    Args:
        dataset_files:    Override the default file paths from ``config.py``.
                          Pass ``None`` to use defaults.
        required_columns: Override the default column requirements from
                          ``config.py``.  Pass ``None`` to use defaults.

    Returns:
        A fully populated :class:`DatasetBundle`.

    Raises:
        DataValidationError: If any file is missing or has missing columns.
    """
    files = dataset_files or DATASET_FILES
    col_spec = required_columns or REQUIRED_COLUMNS

    logger.info("Validating dataset file existence …")
    validate_all_files_exist(files)
    logger.info("All %d dataset files found.", len(files))

    bundle = DatasetBundle()

    # --- Load each table ---
    logger.info("Loading CSV files …")

    bundle.messages_df = load_csv(
        files["messages"],
        col_spec.get("messages"),
        dataset_name="messages",
    )
    bundle.users_df = load_csv(
        files["users"],
        col_spec.get("users"),
        dataset_name="users",
    )
    bundle.groups_df = load_csv(
        files["groups"],
        col_spec.get("groups"),
        dataset_name="groups",
    )
    bundle.group_members_df = load_csv(
        files["group_members"],
        col_spec.get("group_members"),
        dataset_name="group_members",
    )
    bundle.business_accounts_df = load_csv(
        files["business_accounts"],
        col_spec.get("business_accounts"),
        dataset_name="business_accounts",
    )
    bundle.user_business_history_df = load_csv(
        files["user_business_history"],
        col_spec.get("user_business_history"),
        dataset_name="user_business_history",
    )
    bundle.message_history_df = load_csv(
        files["message_history"],
        col_spec.get("message_history"),
        dataset_name="message_history",
    )
    bundle.message_events_df = load_csv(
        files["message_events"],
        col_spec.get("message_events"),
        dataset_name="message_events",
    )
    bundle.images_df = load_csv(
        files["images"],
        col_spec.get("images"),
        dataset_name="images",
    )
    bundle.voice_notes_df = load_csv(
        files["voice_notes"],
        col_spec.get("voice_notes"),
        dataset_name="voice_notes",
    )
    bundle.daily_notification_summary_df = load_csv(
        files["daily_notification_summary"],
        col_spec.get("daily_notification_summary"),
        dataset_name="daily_notification_summary",
    )

    logger.info("All CSV files loaded successfully.")

    # --- Build typed indices ---
    _build_typed_indices(bundle)

    return bundle


def log_dataset_statistics(bundle: DatasetBundle) -> None:
    """Log a concise summary of every loaded dataset table.

    Useful for confirming the data looks right before routing starts.

    Args:
        bundle: A fully loaded :class:`DatasetBundle`.
    """
    tables: list[tuple[str, pd.DataFrame]] = [
        ("messages",                   bundle.messages_df),
        ("users",                      bundle.users_df),
        ("groups",                     bundle.groups_df),
        ("group_members",              bundle.group_members_df),
        ("business_accounts",          bundle.business_accounts_df),
        ("user_business_history",      bundle.user_business_history_df),
        ("message_history",            bundle.message_history_df),
        ("message_events",             bundle.message_events_df),
        ("images",                     bundle.images_df),
        ("voice_notes",                bundle.voice_notes_df),
        ("daily_notification_summary", bundle.daily_notification_summary_df),
    ]

    logger.info("=" * 60)
    logger.info("DATASET STATISTICS")
    logger.info("=" * 60)
    for name, df in tables:
        logger.info("  %-30s  %4d rows  %2d cols", name, len(df), len(df.columns))

    # Extra breakdown for messages
    msgs = bundle.messages_df
    if not msgs.empty and "conversation_type" in msgs.columns:
        for ctype, count in msgs["conversation_type"].value_counts().items():
            logger.info("    messages [%s]: %d", ctype, count)
    if not msgs.empty and "media_type" in msgs.columns:
        for mtype, count in msgs["media_type"].value_counts().items():
            label = mtype if mtype else "(text-only)"
            logger.info("    messages media [%s]: %d", label, count)

    # Coverage check: every message_id should have at least one history event
    history_users = set(bundle.message_history_by_user.keys())
    message_users = {m.user_id for m in bundle.messages.values()}
    cold_start = message_users - history_users
    if cold_start:
        logger.warning(
            "  Cold-start users (no history): %d — %s",
            len(cold_start),
            sorted(cold_start),
        )
    else:
        logger.info("  All receiving users have historical messages.")

    logger.info("=" * 60)
