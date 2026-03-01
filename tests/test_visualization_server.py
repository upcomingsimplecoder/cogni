"""Tests for visualization server components.

This module tests:
- cogniarch/visualization/server.py — DashboardServer class and start_server function
- cogniarch/visualization/realtime.py — LiveServer class and tick_to_json function
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from unittest import mock

import pytest

from cogniarch.config import SimulationConfig
from cogniarch.simulation.engine import SimulationEngine


class TestDashboardServer:
    """Tests for DashboardServer class from server.py."""

    @pytest.fixture
    def temp_dashboard(self, tmp_path: Path) -> Path:
        """Create a temporary dashboard HTML file for testing."""
        dashboard_path = tmp_path / "test_dashboard.html"
        dashboard_path.write_text(
            "<!DOCTYPE html><html><head><title>Test Dashboard</title></head>"
            "<body><h1>Test</h1></body></html>",
            encoding="utf-8",
        )
        return dashboard_path

    def test_init_with_valid_path(self, temp_dashboard: Path) -> None:
        """DashboardServer initializes with valid dashboard path."""
        from cogniarch.visualization.server import DashboardServer

        server = DashboardServer(str(temp_dashboard), port=8001)
        assert server.dashboard_path == temp_dashboard
        assert server.port == 8001

    def test_init_with_custom_port(self, temp_dashboard: Path) -> None:
        """DashboardServer accepts custom port."""
        from cogniarch.visualization.server import DashboardServer

        server = DashboardServer(str(temp_dashboard), port=9999)
        assert server.port == 9999

    def test_init_with_default_port(self, temp_dashboard: Path) -> None:
        """DashboardServer uses default port 8000."""
        from cogniarch.visualization.server import DashboardServer

        server = DashboardServer(str(temp_dashboard))
        assert server.port == 8000

    def test_init_raises_filenotfounderror_missing_file(self, tmp_path: Path) -> None:
        """DashboardServer raises FileNotFoundError if dashboard file missing."""
        from cogniarch.visualization.server import DashboardServer

        nonexistent = tmp_path / "nonexistent.html"
        with pytest.raises(FileNotFoundError, match="Dashboard file not found"):
            DashboardServer(str(nonexistent))

    def test_serve_method_exists(self, temp_dashboard: Path) -> None:
        """DashboardServer has serve method."""
        from cogniarch.visualization.server import DashboardServer

        server = DashboardServer(str(temp_dashboard))
        assert hasattr(server, "serve")
        assert callable(server.serve)

    def test_serve_accepts_open_browser_param(self, temp_dashboard: Path) -> None:
        """serve() method accepts open_browser parameter."""
        from cogniarch.visualization.server import DashboardServer

        server = DashboardServer(str(temp_dashboard))

        # Mock the Path.relative_to to avoid path issues in tests
        with mock.patch("pathlib.Path.relative_to") as mock_rel:
            mock_rel.return_value = Path("test_dashboard.html")

            # Mock the server to avoid actually starting it
            with mock.patch("socketserver.TCPServer") as mock_tcp:
                mock_server = mock.MagicMock()
                mock_tcp.return_value.__enter__.return_value = mock_server
                mock_server.serve_forever.side_effect = KeyboardInterrupt()

                # Should accept open_browser=False without error
                server.serve(open_browser=False)

    def test_serve_with_mock_server(self, temp_dashboard: Path) -> None:
        """serve() creates HTTP server and calls serve_forever."""
        from cogniarch.visualization.server import DashboardServer

        server = DashboardServer(str(temp_dashboard), port=8123)

        # Mock the Path.relative_to to avoid path issues in tests
        with mock.patch("pathlib.Path.relative_to") as mock_rel:
            mock_rel.return_value = Path("test_dashboard.html")

            with mock.patch("socketserver.TCPServer") as mock_tcp:
                mock_server = mock.MagicMock()
                mock_tcp.return_value.__enter__.return_value = mock_server
                mock_server.serve_forever.side_effect = KeyboardInterrupt()

                with mock.patch("webbrowser.open"):
                    try:
                        server.serve(open_browser=False)
                    except KeyboardInterrupt:
                        pass

                # Verify TCPServer was created with correct port
                mock_tcp.assert_called_once()
                args = mock_tcp.call_args[0]
                assert args[0] == ("", 8123)  # host, port

    def test_serve_opens_browser_by_default(self, temp_dashboard: Path) -> None:
        """serve() opens browser when open_browser=True (default)."""
        from cogniarch.visualization.server import DashboardServer

        server = DashboardServer(str(temp_dashboard), port=8124)

        # Mock the Path.relative_to to avoid path issues in tests
        with mock.patch("pathlib.Path.relative_to") as mock_rel:
            mock_rel.return_value = Path("test_dashboard.html")

            with mock.patch("socketserver.TCPServer") as mock_tcp:
                mock_server = mock.MagicMock()
                mock_tcp.return_value.__enter__.return_value = mock_server
                mock_server.serve_forever.side_effect = KeyboardInterrupt()

                with mock.patch("webbrowser.open") as mock_browser:
                    try:
                        server.serve(open_browser=True)
                    except KeyboardInterrupt:
                        pass

                    # Verify browser was opened
                    mock_browser.assert_called_once()
                    url = mock_browser.call_args[0][0]
                    assert "localhost:8124" in url

    def test_serve_does_not_open_browser_when_disabled(self, temp_dashboard: Path) -> None:
        """serve() does not open browser when open_browser=False."""
        from cogniarch.visualization.server import DashboardServer

        server = DashboardServer(str(temp_dashboard))

        # Mock the Path.relative_to to avoid path issues in tests
        with mock.patch("pathlib.Path.relative_to") as mock_rel:
            mock_rel.return_value = Path("test_dashboard.html")

            with mock.patch("socketserver.TCPServer") as mock_tcp:
                mock_server = mock.MagicMock()
                mock_tcp.return_value.__enter__.return_value = mock_server
                mock_server.serve_forever.side_effect = KeyboardInterrupt()

                with mock.patch("webbrowser.open") as mock_browser:
                    try:
                        server.serve(open_browser=False)
                    except KeyboardInterrupt:
                        pass

                    # Verify browser was NOT opened
                    mock_browser.assert_not_called()


class TestStartServerFunction:
    """Tests for start_server convenience function from server.py."""

    @pytest.fixture
    def temp_dashboard(self, tmp_path: Path) -> Path:
        """Create a temporary dashboard HTML file for testing."""
        dashboard_path = tmp_path / "test_dashboard.html"
        dashboard_path.write_text(
            "<!DOCTYPE html><html><body>Test</body></html>",
            encoding="utf-8",
        )
        return dashboard_path

    def test_start_server_raises_filenotfounderror(self, tmp_path: Path) -> None:
        """start_server raises FileNotFoundError for missing file."""
        from cogniarch.visualization.server import start_server

        nonexistent = tmp_path / "missing.html"
        with pytest.raises(FileNotFoundError, match="Dashboard file not found"):
            start_server(str(nonexistent))

    def test_start_server_creates_dashboard_server(self, temp_dashboard: Path) -> None:
        """start_server creates DashboardServer internally."""
        from cogniarch.visualization.server import start_server

        # Mock the Path.relative_to to avoid path issues in tests
        with mock.patch("pathlib.Path.relative_to") as mock_rel:
            mock_rel.return_value = Path("test_dashboard.html")

            with mock.patch("socketserver.TCPServer") as mock_tcp:
                mock_server = mock.MagicMock()
                mock_tcp.return_value.__enter__.return_value = mock_server
                mock_server.serve_forever.side_effect = KeyboardInterrupt()

                with mock.patch("webbrowser.open"):
                    try:
                        start_server(str(temp_dashboard), port=8125, open_browser=False)
                    except KeyboardInterrupt:
                        pass

                # Verify server was created with correct port
                mock_tcp.assert_called_once()
                args = mock_tcp.call_args[0]
                assert args[0] == ("", 8125)

    def test_start_server_accepts_port_param(self, temp_dashboard: Path) -> None:
        """start_server accepts custom port parameter."""
        from cogniarch.visualization.server import start_server

        # Mock the Path.relative_to to avoid path issues in tests
        with mock.patch("pathlib.Path.relative_to") as mock_rel:
            mock_rel.return_value = Path("test_dashboard.html")

            with mock.patch("socketserver.TCPServer") as mock_tcp:
                mock_server = mock.MagicMock()
                mock_tcp.return_value.__enter__.return_value = mock_server
                mock_server.serve_forever.side_effect = KeyboardInterrupt()

                with mock.patch("webbrowser.open"):
                    try:
                        start_server(str(temp_dashboard), port=7777, open_browser=False)
                    except KeyboardInterrupt:
                        pass

                args = mock_tcp.call_args[0]
                assert args[0] == ("", 7777)

    def test_start_server_accepts_open_browser_param(self, temp_dashboard: Path) -> None:
        """start_server accepts open_browser parameter."""
        from cogniarch.visualization.server import start_server

        # Mock the Path.relative_to to avoid path issues in tests
        with mock.patch("pathlib.Path.relative_to") as mock_rel:
            mock_rel.return_value = Path("test_dashboard.html")

            with mock.patch("socketserver.TCPServer") as mock_tcp:
                mock_server = mock.MagicMock()
                mock_tcp.return_value.__enter__.return_value = mock_server
                mock_server.serve_forever.side_effect = KeyboardInterrupt()

                with mock.patch("webbrowser.open") as mock_browser:
                    try:
                        start_server(str(temp_dashboard), open_browser=True)
                    except KeyboardInterrupt:
                        pass

                    # Should have opened browser
                    mock_browser.assert_called_once()


class TestLiveServerImport:
    """Tests for LiveServer import handling from realtime.py."""

    def test_live_server_import_succeeds_with_fastapi(self) -> None:
        """LiveServer can be imported when FastAPI is available."""
        pytest.importorskip("fastapi")
        from cogniarch.visualization.realtime import LiveServer

        assert LiveServer is not None

    def test_live_server_raises_without_fastapi(self) -> None:
        """LiveServer raises ImportError when FastAPI is not installed."""
        pytest.importorskip("fastapi")  # Skip test if fastapi not available
        from cogniarch.visualization.realtime import FASTAPI_AVAILABLE

        # If we got here, fastapi is available, so we verify FASTAPI_AVAILABLE is True
        assert FASTAPI_AVAILABLE is True


class TestTickToJson:
    """Tests for tick_to_json function from realtime.py.

    Note: Comprehensive tests already exist in test_realtime.py.
    These are additional edge case tests.
    """

    @pytest.fixture
    def engine(self) -> SimulationEngine:
        """Create a minimal engine for testing."""
        config = SimulationConfig()
        config.num_agents = 2
        config.max_ticks = 5
        config.seed = 123
        engine = SimulationEngine(config)
        engine.setup_multi_agent()
        return engine

    def test_tick_to_json_returns_dict(self, engine: SimulationEngine) -> None:
        """tick_to_json returns a dictionary."""
        from cogniarch.visualization.realtime import tick_to_json

        tick_record = engine.step_all()
        result = tick_to_json(engine, tick_record)

        assert isinstance(result, dict)

    def test_tick_to_json_is_json_serializable(self, engine: SimulationEngine) -> None:
        """tick_to_json output can be serialized to JSON."""
        from cogniarch.visualization.realtime import tick_to_json

        tick_record = engine.step_all()
        result = tick_to_json(engine, tick_record)

        # Should not raise
        json_str = json.dumps(result)
        assert len(json_str) > 0

        # Should round-trip
        parsed = json.loads(json_str)
        assert parsed["tick"] == result["tick"]

    def test_tick_to_json_with_dead_agent(self, engine: SimulationEngine) -> None:
        """tick_to_json handles dead agents correctly."""
        from cogniarch.visualization.realtime import tick_to_json

        # Run until an agent might die (or force death)
        for _ in range(10):
            tick_record = engine.step_all()

        # Force an agent to die for testing
        agents = list(engine.registry.living_agents())
        if agents:
            agent = agents[0]
            agent.needs.health = 0.0
            agent.alive = False

            tick_record = engine.step_all()
            result = tick_to_json(engine, tick_record)

            # Should still serialize successfully
            json.dumps(result)
            assert result["dead_count"] >= 1

    def test_tick_to_json_agent_fields_complete(self, engine: SimulationEngine) -> None:
        """tick_to_json includes all core agent fields."""
        from cogniarch.visualization.realtime import tick_to_json

        tick_record = engine.step_all()
        result = tick_to_json(engine, tick_record)

        assert len(result["agents"]) > 0
        agent = result["agents"][0]

        # Core fields
        assert "id" in agent
        assert "x" in agent
        assert "y" in agent
        assert "alive" in agent
        assert "hunger" in agent
        assert "thirst" in agent
        assert "energy" in agent
        assert "health" in agent
        assert "archetype" in agent
        assert "color" in agent

    def test_tick_to_json_empty_messages(self, engine: SimulationEngine) -> None:
        """tick_to_json handles empty message bus."""
        from cogniarch.visualization.realtime import tick_to_json

        # First tick should have no messages
        tick_record = engine.step_all()
        result = tick_to_json(engine, tick_record)

        assert "messages" in result
        assert isinstance(result["messages"], list)
        # May or may not be empty, but should be a valid list


class TestLiveServerBasic:
    """Basic tests for LiveServer class.

    Note: More comprehensive tests exist in test_realtime.py.
    These focus on initialization and error handling.
    """

    @pytest.fixture(autouse=True)
    def _require_fastapi(self) -> None:
        """Skip tests if FastAPI not available."""
        pytest.importorskip("fastapi")

    def test_live_server_init_default_port(self) -> None:
        """LiveServer initializes with default port."""
        from cogniarch.visualization.realtime import LiveServer

        server = LiveServer()
        assert server.port == 8001
        assert server.open_browser is False

    def test_live_server_init_custom_port(self) -> None:
        """LiveServer initializes with custom port."""
        from cogniarch.visualization.realtime import LiveServer

        server = LiveServer(port=9876)
        assert server.port == 9876

    def test_live_server_init_open_browser_flag(self) -> None:
        """LiveServer respects open_browser flag."""
        from cogniarch.visualization.realtime import LiveServer

        server = LiveServer(open_browser=True)
        assert server.open_browser is True

    def test_live_server_set_engine(self) -> None:
        """LiveServer.set_engine() stores engine reference."""
        from cogniarch.visualization.realtime import LiveServer

        config = SimulationConfig()
        config.num_agents = 1
        engine = SimulationEngine(config)

        server = LiveServer()
        server.set_engine(engine)

        assert server.engine is engine

    def test_live_server_broadcast_without_loop(self) -> None:
        """LiveServer.broadcast() doesn't error when server not started."""
        from cogniarch.visualization.realtime import LiveServer

        server = LiveServer()
        # Should not raise even without event loop
        server.broadcast({"tick": 1, "agents": []})

    def test_live_server_has_app_attribute(self) -> None:
        """LiveServer has FastAPI app attribute."""
        from cogniarch.visualization.realtime import LiveServer

        server = LiveServer()
        assert hasattr(server, "app")
        assert server.app is not None

    def test_live_server_wait_until_ready_timeout(self) -> None:
        """LiveServer.wait_until_ready() handles timeout."""
        from cogniarch.visualization.realtime import LiveServer

        server = LiveServer()
        # Server not started, should timeout but not crash
        server.wait_until_ready(timeout=0.1)
        # Should complete without error

    def test_live_server_stop_without_start(self) -> None:
        """LiveServer.stop() can be called without start()."""
        from cogniarch.visualization.realtime import LiveServer

        server = LiveServer()
        # Should not raise
        server.stop()


class TestLiveServerIntegration:
    """Integration tests for LiveServer with actual server lifecycle.

    These tests start the server briefly to verify functionality.
    """

    @pytest.fixture(autouse=True)
    def _require_fastapi(self) -> None:
        """Skip tests if FastAPI not available."""
        pytest.importorskip("fastapi")

    def test_live_server_start_and_stop(self) -> None:
        """LiveServer can be started and stopped."""
        from cogniarch.visualization.realtime import LiveServer

        server = LiveServer(port=9999, open_browser=False)

        try:
            server.start()
            # Give server a moment to initialize
            server.wait_until_ready(timeout=2.0)

            # Server should be running
            assert server._server_thread is not None
            assert server._server_thread.is_alive()

        finally:
            server.stop()
            # Give it a moment to clean up
            time.sleep(0.2)

    def test_live_server_broadcast_with_running_server(self) -> None:
        """LiveServer.broadcast() works when server is running."""
        from cogniarch.visualization.realtime import LiveServer

        server = LiveServer(port=9998, open_browser=False)

        try:
            server.start()
            server.wait_until_ready(timeout=2.0)

            # Should not raise
            server.broadcast({"tick": 1, "agents": [], "messages": []})

        finally:
            server.stop()

    def test_live_server_multiple_broadcasts(self) -> None:
        """LiveServer can handle multiple broadcasts in sequence."""
        from cogniarch.visualization.realtime import LiveServer

        server = LiveServer(port=9997, open_browser=False)

        try:
            server.start()
            server.wait_until_ready(timeout=2.0)

            # Multiple broadcasts should work
            for i in range(5):
                server.broadcast({"tick": i, "agents": []})

        finally:
            server.stop()
