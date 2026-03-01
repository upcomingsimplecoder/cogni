"""Centralized logging configuration for CogniArch.

Call setup_logging() once at application startup (main.py or api app).
"""

import logging
import os
import sys


def setup_logging(default_level: str | None = None) -> None:
    """Configure project-wide logging.

    Reads log level from:
    1. default_level parameter (if provided)
    2. AUTOCOG_LOG_LEVEL environment variable
    3. Falls back to "INFO"

    Format: timestamp [LEVEL] module: message
    """
    level_name = default_level or os.environ.get("AUTOCOG_LOG_LEVEL", "INFO")
    level = getattr(logging, level_name.upper(), logging.INFO)

    # Configure root logger for the cogniarch namespace
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )

    # Only configure cogniarch loggers (don't touch third-party)
    cogni_logger = logging.getLogger("cogniarch")
    cogni_logger.setLevel(level)
    if not cogni_logger.handlers:
        cogni_logger.addHandler(handler)
    cogni_logger.propagate = False
