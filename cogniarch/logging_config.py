"""Centralized logging configuration for CogniArch.

Call setup_logging() once at application startup (main.py or api app).
"""

import json as _json
import logging
import os
import sys


class JSONFormatter(logging.Formatter):
    """JSON log formatter for structured logging."""

    def format(self, record: logging.LogRecord) -> str:
        log_entry = {
            "timestamp": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info and record.exc_info[0] is not None:
            log_entry["exception"] = self.formatException(record.exc_info)
        return _json.dumps(log_entry)


def setup_logging(default_level: str | None = None) -> None:
    """Configure project-wide logging.

    Reads log level from:
    1. default_level parameter (if provided)
    2. AUTOCOG_LOG_LEVEL environment variable
    3. Falls back to "INFO"

    Log format from:
    1. AUTOCOG_LOG_FORMAT environment variable ("json" for JSON, default: "text")
    """
    level_name = default_level or os.environ.get("AUTOCOG_LOG_LEVEL", "INFO")
    level = getattr(logging, level_name.upper(), logging.INFO)
    log_format = os.environ.get("AUTOCOG_LOG_FORMAT", "text").lower()

    handler = logging.StreamHandler(sys.stderr)

    if log_format == "json":
        handler.setFormatter(JSONFormatter(datefmt="%Y-%m-%dT%H:%M:%S"))
    else:
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )

    cogni_logger = logging.getLogger("cogniarch")
    cogni_logger.setLevel(level)
    if not cogni_logger.handlers:
        cogni_logger.addHandler(handler)
    cogni_logger.propagate = False
