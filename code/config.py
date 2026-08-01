"""
config.py
---------
Central configuration for the WhatsApp Notification Router.

Responsibilities:
  - Resolve all filesystem paths relative to the project root so the code
    is portable across machines and working directories.
  - Define dataset schema constants (required files and their required columns)
    so validation logic never has to hard-code strings.
  - Define domain constants (allowed action/message_type values, output column
    order) that are shared across every module.
  - Configure the root logger once so every module that calls
    ``logging.getLogger(__name__)`` inherits the same handler/formatter.

Nothing in this file performs I/O or imports third-party libraries.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Filesystem Paths
# ---------------------------------------------------------------------------

# Resolve paths from this file's location so they work regardless of where
# the interpreter is invoked.
_THIS_FILE: Path = Path(__file__).resolve()

#: Root of the repository (parent of code/).
PROJECT_ROOT: Path = _THIS_FILE.parent.parent

#: Directory that holds all participant-facing CSV files and media.
DATASET_DIR: Path = PROJECT_ROOT / "dataset"

#: Sub-directory containing image files.
MEDIA_IMAGES_DIR: Path = DATASET_DIR / "media" / "images"

#: Sub-directory containing audio files.
MEDIA_AUDIO_DIR: Path = DATASET_DIR / "media" / "audio"

#: Blank submission template written by the output writer.
OUTPUT_CSV_PATH: Path = DATASET_DIR / "output.csv"

#: Solved examples used only to understand the expected output style.
SAMPLE_MESSAGES_PATH: Path = DATASET_DIR / "sample_messages.csv"


# ---------------------------------------------------------------------------
# Dataset File Registry
# ---------------------------------------------------------------------------
# Maps a logical name to its path.  Every entry is validated at startup.

DATASET_FILES: dict[str, Path] = {
    "messages":                   DATASET_DIR / "messages.csv",
    "users":                      DATASET_DIR / "users.csv",
    "groups":                     DATASET_DIR / "groups.csv",
    "group_members":              DATASET_DIR / "group_members.csv",
    "business_accounts":          DATASET_DIR / "business_accounts.csv",
    "user_business_history":      DATASET_DIR / "user_business_history.csv",
    "message_history":            DATASET_DIR / "message_history.csv",
    "message_events":             DATASET_DIR / "message_events.csv",
    "images":                     DATASET_DIR / "images.csv",
    "voice_notes":                DATASET_DIR / "voice_notes.csv",
    "daily_notification_summary": DATASET_DIR / "daily_notification_summary.csv",
}

# ---------------------------------------------------------------------------
# Required Column Registry
# ---------------------------------------------------------------------------
# Maps each logical dataset name to the minimum set of columns that must be
# present.  The loader raises DataValidationError if any are missing.

REQUIRED_COLUMNS: dict[str, list[str]] = {
    "messages": [
        "message_id",
        "user_id",
        "conversation_type",
        "created_at",
        "message_text",
        "media_type",
        "media_id",
        "forwarded_count",
    ],
    "users": [
        "user_id",
        "do_not_disturb_window",
        "messages_opened_30d",
        "messages_replied_30d",
        "notifications_dismissed_30d",
        "messages_reported_30d",
    ],
    "groups": [
        "group_id",
        "group_name",
        "group_type",
        "member_count",
        "admin_count",
        "messages_30d",
    ],
    "group_members": [
        "group_id",
        "user_id",
        "role",
        "messages_sent_30d",
        "messages_read_30d",
        "replies_sent_30d",
        "notifications_dismissed_30d",
        "group_muted_by_user",
    ],
    "business_accounts": [
        "business_id",
        "display_name",
        "brand_name",
        "category",
        "verified",
        "official_domain",
        "domain_used_by_sender",
        "account_age_days",
        "messages_sent_30d",
        "user_reports_30d",
        "domain_used_by_sender_age_days",
    ],
    "user_business_history": [
        "user_id",
        "business_id",
        "why_user_knows_account",
        "allows_promotions",
        "activity_count_180d",
        "messages_opened_30d",
        "messages_dismissed_30d",
    ],
    "message_history": [
        "message_id",
        "user_id",
        "conversation_type",
        "created_at",
        "message_text",
        "media_type",
        "media_id",
        "forwarded_count",
    ],
    "message_events": [
        "user_id",
        "message_id",
        "message_opened",
        "message_replied",
        "notification_dismissed",
        "muted_after_message",
        "message_reported",
    ],
    "images": [
        "image_id",
        "file_path",
    ],
    "voice_notes": [
        "voice_note_id",
        "file_path",
    ],
    "daily_notification_summary": [
        "user_id",
        "date",
        "notifications_sent",
        "notifications_dismissed",
    ],
}

# ---------------------------------------------------------------------------
# Domain Constants
# ---------------------------------------------------------------------------

#: Valid values for the ``action`` output column.
ALLOWED_ACTIONS: frozenset[str] = frozenset({"notify", "digest", "mute"})

#: Valid values for the ``message_type`` output column.
ALLOWED_MESSAGE_TYPES: frozenset[str] = frozenset(
    {
        "personal",
        "urgent",
        "event",
        "payment",
        "business_update",
        "promotion",
        "greeting",
        "forward",
        "spam",
        "scam",
        "unknown",
    }
)

#: Exact column order required by the submission contract.
OUTPUT_COLUMNS: list[str] = [
    "message_id",
    "action",
    "message_type",
    "reason",
    "confidence",
    "evidence_message_ids",
]

#: Sentinel written to evidence_message_ids when no useful evidence exists.
NO_EVIDENCE_SENTINEL: str = "none"

#: Separator used between multiple evidence IDs.
EVIDENCE_SEPARATOR: str = ";"

# ---------------------------------------------------------------------------
# Conversation Type Constants
# ---------------------------------------------------------------------------

CONV_PERSONAL: str = "personal"
CONV_GROUP: str = "group"
CONV_BUSINESS: str = "business"

ALLOWED_CONVERSATION_TYPES: frozenset[str] = frozenset(
    {CONV_PERSONAL, CONV_GROUP, CONV_BUSINESS}
)

# ---------------------------------------------------------------------------
# Logging Configuration
# ---------------------------------------------------------------------------

#: Log level used throughout the application.
LOG_LEVEL: int = logging.INFO

#: Format applied to every log record.
LOG_FORMAT: str = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"

#: Date format for log timestamps.
LOG_DATE_FORMAT: str = "%Y-%m-%d %H:%M:%S"


def configure_logging(level: int = LOG_LEVEL) -> None:
    """Configure the root logger with a consistent format.

    Call this **once** at application startup (in ``main.py``).  All
    subsequent ``logging.getLogger(__name__)`` calls in other modules will
    automatically inherit this configuration.

    Args:
        level: Python logging level constant (e.g. ``logging.DEBUG``).
               Defaults to :data:`LOG_LEVEL`.
    """
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(level)
    handler.setFormatter(logging.Formatter(fmt=LOG_FORMAT, datefmt=LOG_DATE_FORMAT))

    root = logging.getLogger()
    # Avoid duplicate handlers if called more than once (e.g. in tests).
    if not root.handlers:
        root.addHandler(handler)
    root.setLevel(level)
