"""Tests for LLM error visibility and correct diagnosis."""

from unittest.mock import MagicMock

from cogniarch.awareness.types import Reflection, Sensation
from cogniarch.cognition.strategies.llm import LLMStrategy


def _make_sensation():
    return Sensation(
        tick=5,
        own_position=(5, 5),
        own_needs={"hunger": 80, "thirst": 75, "energy": 90, "health": 100},
        own_traits={
            "cooperation_tendency": 0.5,
            "curiosity": 0.5,
            "risk_tolerance": 0.5,
            "resource_sharing": 0.5,
            "aggression": 0.5,
            "sociability": 0.5,
        },
        own_inventory={},
        visible_tiles=[],
        visible_agents=[],
        incoming_messages=[],
    )


def _make_reflection():
    return Reflection(
        threat_level=0.3,
        opportunity_score=0.5,
        need_trends={},
        last_action_succeeded=True,
    )


def test_llm_failure_logs_exception_detail():
    """LLM failures should log the specific exception type and message.

    The cogniarch namespace logger has propagate=False (see logging_config.py),
    so pytest's caplog can't see records. We attach our own handler directly
    to capture log output reliably.
    """
    import logging

    # Attach a handler directly to the LLM logger to capture output
    captured_records: list[logging.LogRecord] = []

    class _Collector(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            captured_records.append(record)

    llm_logger = logging.getLogger("cogniarch.cognition.strategies.llm")
    collector = _Collector(level=logging.WARNING)
    llm_logger.addHandler(collector)

    try:
        strategy = LLMStrategy(base_url="http://fake:1234/v1", call_interval=1)
        strategy._prefill_supported = False

        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = ConnectionError(
            "Connection refused"
        )
        strategy._client = mock_client

        strategy.form_intention(_make_sensation(), _make_reflection())
    finally:
        llm_logger.removeHandler(collector)

    messages = [r.getMessage() for r in captured_records]
    assert any(
        "ConnectionError" in msg and "Connection refused" in msg for msg in messages
    ), f"Expected exception details in log, got: {messages}"


def test_network_error_not_misdiagnosed_as_prefill():
    """Network errors should not permanently disable prefill."""
    strategy = LLMStrategy(base_url="http://fake:1234/v1", call_interval=1)
    assert strategy._prefill_supported is None

    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = ConnectionError("Connection refused")
    strategy._client = mock_client

    strategy.form_intention(_make_sensation(), _make_reflection())

    # Network error should NOT disable prefill — only API rejection should
    assert strategy._prefill_supported is not False, (
        "Network error should not disable prefill — only API rejection should"
    )
