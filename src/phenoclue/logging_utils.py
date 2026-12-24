"""Logging configuration for PhenoCLUE.

Every log line contains an ISO timestamp, log level, logger name and message.
Files are written under the repository-level ``logs/phenoclue`` directory, as
required by the project logging convention, while a concise stream handler keeps
the CLI readable.
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime
from pathlib import Path

from phenoclue.config import DEFAULT_LOG_DIR


def configure_logging(
    run_name: str,
    *,
    log_dir: Path | None = None,
    level: int = logging.INFO,
) -> tuple[logging.Logger, Path]:
    """Create a run-specific logger writing to both file and stderr.

    Parameters
    ----------
    run_name
        Short identifier included in the log filename (e.g. ``build_concept``).
    log_dir
        Override for the log directory; defaults to ``logs/phenoclue`` at the
        repository root.
    level
        Logging level for the handlers.

    Returns
    -------
    (logger, log_path)
        The configured logger and the absolute path of the log file.
    """
    resolved_dir = log_dir or DEFAULT_LOG_DIR
    resolved_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_name = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in run_name)
    log_path = resolved_dir / f"{safe_name}_{stamp}.log"

    logger = logging.getLogger(f"phenoclue.{run_name}.{stamp}")
    logger.setLevel(level)
    # A fresh logger per invocation avoids duplicate handlers when the CLI is
    # called programmatically multiple times in one process (e.g. tests).
    logger.propagate = False

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S%z",
    )

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler(sys.stderr)
    stream_handler.setLevel(level)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    logger.info("Log file: %s", log_path)
    return logger, log_path


def close_logging(logger: logging.Logger) -> None:
    """Flush and detach all handlers from a logger created by this module."""
    for handler in list(logger.handlers):
        try:
            handler.flush()
            handler.close()
        finally:
            logger.removeHandler(handler)
