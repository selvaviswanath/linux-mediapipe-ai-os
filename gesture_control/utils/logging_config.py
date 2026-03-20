"""
Logging setup: rotating file handler + coloured stderr output.

Call `configure_logging(config)` once at application startup.
"""
from __future__ import annotations

import logging
import logging.handlers
import sys
from pathlib import Path

from gesture_control.config.settings import LoggingConfig

# ANSI colour codes for terminal output
_RESET  = "\033[0m"
_BOLD   = "\033[1m"
_COLOURS = {
    "DEBUG":    "\033[36m",   # Cyan
    "INFO":     "\033[32m",   # Green
    "WARNING":  "\033[33m",   # Yellow
    "ERROR":    "\033[31m",   # Red
    "CRITICAL": "\033[35m",   # Magenta
}


class _ColouredFormatter(logging.Formatter):
    """Formatter that prepends ANSI colour codes to the level name."""

    FMT = "{asctime} {colour}{levelname:<8}{reset} {name}: {message}"
    DATEFMT = "%H:%M:%S"

    def format(self, record: logging.LogRecord) -> str:
        colour  = _COLOURS.get(record.levelname, "")
        record.colour = colour
        record.reset  = _RESET
        formatter = logging.Formatter(
            fmt=self.FMT, datefmt=self.DATEFMT, style="{"
        )
        return formatter.format(record)


def configure_logging(config: LoggingConfig) -> None:
    """
    Install handlers on the root logger.

    • stderr: coloured, human-readable
    • file (optional): plain-text, rotating
    """
    level = getattr(logging, config.level.upper(), logging.INFO)
    root = logging.getLogger()
    root.setLevel(level)

    # Remove any pre-existing handlers to avoid duplicates
    root.handlers.clear()

    # --- Stderr handler ---
    sh = logging.StreamHandler(sys.stderr)
    sh.setLevel(level)
    sh.setFormatter(_ColouredFormatter())
    root.addHandler(sh)

    # --- Optional rotating file handler ---
    if config.log_to_file:
        log_path = Path(config.log_file_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.handlers.RotatingFileHandler(
            log_path,
            maxBytes=config.max_bytes,
            backupCount=config.backup_count,
            encoding="utf-8",
        )
        fh.setLevel(level)
        plain = logging.Formatter(
            fmt="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%S",
        )
        fh.setFormatter(plain)
        root.addHandler(fh)

    logging.getLogger(__name__).info(
        "Logging configured (level=%s, file=%s)",
        config.level.upper(),
        config.log_file_path if config.log_to_file else "disabled",
    )
