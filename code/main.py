"""
main.py
-------
Entry point for the WhatsApp Notification Router.

Full pipeline:
  1. Load & validate all datasets          (data_loader)
  2. Build FeatureStore indices            (feature_store)
  3. Retrieve context for every message    (retrieval)
  4. Engineer features                     (feature_engineering)
  5. Build enriched contexts               (context_builder)
  6. Route every message via LLM           (decision_engine)
  7. Write output.csv                      (inline, output_writer next)

Environment variables required for routing:
  LLM_PROVIDER   : openai | anthropic | gemini   (default: openai)
  OPENAI_API_KEY : required when LLM_PROVIDER=openai
  ANTHROPIC_API_KEY : required when LLM_PROVIDER=anthropic
  GEMINI_API_KEY : required when LLM_PROVIDER=gemini

Usage:
    python code/main.py                          # full pipeline
    python code/main.py --dry-run                # skip LLM, use fallback results
    python code/main.py --limit 10               # route first 10 messages only
"""

from __future__ import annotations

import csv
import logging
import os
import sys
import time
from argparse import ArgumentParser
from pathlib import Path

from config import (
    OUTPUT_COLUMNS,
    OUTPUT_CSV_PATH,
    PROJECT_ROOT,
    configure_logging,
    LOG_LEVEL,
)
from context_builder import ContextBuilder
from data_loader import DataValidationError, load_all_datasets, log_dataset_statistics
from decision_engine import DecisionEngine, DecisionRecord
from feature_engineering import FeatureEngineer
from feature_store import FeatureStore
from llm_client import LLMClient, LLMProviderError
from models import RoutingResult
from postprocessor import FinalPrediction, PostProcessor
from retrieval import RetrievalEngine

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Output writing
# ---------------------------------------------------------------------------

def write_output_csv(predictions: list[FinalPrediction], path: Path) -> None:
    """Write all routing decisions to output.csv in the required column order.

    Args:
        predictions: List of :class:`~postprocessor.FinalPrediction`.
        path:        Destination file path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for pred in predictions:
            writer.writerow(pred.to_output_row())
    logger.info("Output written to %s (%d rows)", path, len(predictions))


def validate_output_completeness(
    predictions: list[FinalPrediction],
    expected_message_ids: list[str],
) -> list[str]:
    """Return a list of message_ids that are missing from predictions."""
    produced = {p.message_id for p in predictions}
    return [mid for mid in expected_message_ids if mid not in produced]


# ---------------------------------------------------------------------------
# CLI argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> tuple[bool, int]:
    """Parse --dry-run and --limit CLI flags."""
    parser = ArgumentParser(description="WhatsApp Notification Router")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Skip LLM calls; use fallback routing results.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Process only the first N messages (0 = all).",
    )
    args = parser.parse_args()
    return args.dry_run, args.limit


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main() -> int:
    """Run the full notification router pipeline.

    Returns:
        Exit code: 0 = success, 1 = data error, 2 = unexpected error.
    """
    dry_run, limit = parse_args()
    # Load .env from project root if it exists (key can also be set in env directly)
    try:
        from dotenv import load_dotenv
        load_dotenv(PROJECT_ROOT / ".env")
    except ImportError:
        pass  # python-dotenv not required; env vars work directly
    configure_logging(LOG_LEVEL)

    logger.info("=" * 60)
    logger.info("WhatsApp Notification Router")
    logger.info("Project root : %s", PROJECT_ROOT)
    logger.info("Dry run      : %s", dry_run)
    logger.info("Message limit: %s", limit if limit > 0 else "all")
    logger.info("=" * 60)

    t_start = time.perf_counter()

    # ------------------------------------------------------------------
    # Step 1: Load datasets
    # ------------------------------------------------------------------
    try:
        logger.info("Step 1 / 6 — Loading datasets …")
        bundle = load_all_datasets()
    except DataValidationError as exc:
        logger.error("Dataset validation failed:\n%s", exc)
        return 1
    except Exception as exc:
        logger.exception("Unexpected error during data loading: %s", exc)
        return 2

    log_dataset_statistics(bundle)

    # ------------------------------------------------------------------
    # Step 2: FeatureStore
    # ------------------------------------------------------------------
    try:
        logger.info("Step 2 / 6 — Building FeatureStore …")
        store = FeatureStore.from_bundle(bundle)
    except Exception as exc:
        logger.exception("FeatureStore construction failed: %s", exc)
        return 2

    # ------------------------------------------------------------------
    # Step 3: Retrieval
    # ------------------------------------------------------------------
    try:
        logger.info("Step 3 / 6 — Retrieving context …")
        engine   = RetrievalEngine(store)
        messages = list(bundle.messages.values())
        if limit > 0:
            messages = messages[:limit]
        contexts = engine.retrieve_all(messages)
    except Exception as exc:
        logger.exception("Retrieval engine failed: %s", exc)
        return 2

    # ------------------------------------------------------------------
    # Step 4: Feature engineering
    # ------------------------------------------------------------------
    try:
        logger.info("Step 4 / 6 — Engineering features …")
        fe       = FeatureEngineer()
        features = fe.engineer_all(contexts)
    except Exception as exc:
        logger.exception("Feature engineering failed: %s", exc)
        return 2

    # ------------------------------------------------------------------
    # Step 5: Context building
    # ------------------------------------------------------------------
    try:
        logger.info("Step 5 / 6 — Building enriched contexts …")
        cb       = ContextBuilder()
        pairs    = list(zip(contexts, features))
        enriched = cb.build_all(pairs)
    except Exception as exc:
        logger.exception("Context builder failed: %s", exc)
        return 2

    # Feature diagnostics
    injections = [ec for ec in enriched if ec.injection_detected]
    high_risk  = [ec for ec in enriched if ec.is_high_risk]
    logger.info(
        "Pre-routing signals — injections: %d  high_risk: %d  total: %d",
        len(injections), len(high_risk), len(enriched),
    )

    # ------------------------------------------------------------------
    # Step 6: Decision Engine
    # ------------------------------------------------------------------
    records: list[DecisionRecord] = []

    if dry_run:
        logger.info("Step 6 / 7 — DRY RUN: skipping LLM, generating fallback results …")
        from decision_engine import _FALLBACK_ACTION, _FALLBACK_TYPE, _FALLBACK_CONF
        for ec in enriched:
            dr_result = RoutingResult(
                message_id=ec.message_id,
                action=_FALLBACK_ACTION,
                message_type=_FALLBACK_TYPE,
                reason="Dry-run mode — LLM not called.",
                confidence=_FALLBACK_CONF,
                evidence_message_ids="none",
            )
            records.append(DecisionRecord(
                message_id=ec.message_id,
                result=dr_result,
                fallback_used=True,
            ))
        logger.info("Dry run: %d fallback records produced.", len(records))
    else:
        logger.info("Step 6 / 7 — Running Decision Engine …")
        try:
            llm = LLMClient()
        except LLMProviderError as exc:
            logger.error(
                "LLM provider not configured: %s\n"
                "Set the API key env var or use --dry-run.", exc,
            )
            return 1
        decision_engine = DecisionEngine(llm_client=llm)
        records = decision_engine.decide_all(enriched)

    # ------------------------------------------------------------------
    # Step 7: Post-processing (validation + evidence selection + calibration)
    # ------------------------------------------------------------------
    try:
        logger.info("Step 7 / 7 — Post-processing …")
        pp           = PostProcessor.from_bundle(bundle)
        predictions  = pp.process_all(records, enriched)
    except Exception as exc:
        logger.exception("PostProcessor failed: %s", exc)
        return 2

    # ------------------------------------------------------------------
    # Output writing
    # ------------------------------------------------------------------
    try:
        write_output_csv(predictions, OUTPUT_CSV_PATH)
        missing = validate_output_completeness(
            predictions, [m.message_id for m in messages]
        )
        if missing:
            logger.error(
                "Output missing %d message_ids: %s", len(missing), missing[:10]
            )
            return 2
        logger.info("Output validation passed — all %d messages present.", len(predictions))
    except Exception as exc:
        logger.exception("Output writing failed: %s", exc)
        return 2

    # ------------------------------------------------------------------
    # Final summary
    # ------------------------------------------------------------------
    elapsed = time.perf_counter() - t_start
    action_counts: dict[str, int] = {}
    for p in predictions:
        action_counts[p.action] = action_counts.get(p.action, 0) + 1

    fallback_count  = sum(1 for p in predictions if p.fallback_used)
    val_issue_count = sum(
        len(p.validation_report.issues)
        for p in predictions if p.validation_report
    )
    avg_conf = sum(p.confidence for p in predictions) / max(len(predictions), 1)
    with_ev  = sum(
        1 for p in predictions
        if p.evidence_message_ids not in ("none", "")
    )

    logger.info("=" * 60)
    logger.info("Pipeline complete in %.2fs", elapsed)
    logger.info("Messages routed      : %d", len(predictions))
    logger.info("  notify             : %d", action_counts.get("notify", 0))
    logger.info("  digest             : %d", action_counts.get("digest", 0))
    logger.info("  mute               : %d", action_counts.get("mute", 0))
    logger.info("  fallbacks          : %d", fallback_count)
    logger.info("  validation issues  : %d", val_issue_count)
    logger.info("  avg confidence     : %.3f", avg_conf)
    logger.info("  with evidence      : %d", with_ev)
    logger.info("Output               : %s", OUTPUT_CSV_PATH)
    logger.info("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
