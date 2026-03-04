"""Tests for ad-hoc simulation endpoint."""

import pytest

try:
    from httpx import ASGITransport, AsyncClient

    HAS_HTTPX = True
except ImportError:
    HAS_HTTPX = False

pytestmark = pytest.mark.skipif(not HAS_HTTPX, reason="httpx not installed")


@pytest.fixture
def app():
    from cogniarch.api.app import app

    return app


@pytest.mark.asyncio
async def test_simulate_endpoint_exists(app):
    """POST /simulate should exist and accept config."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/simulate",
            json={"num_agents": 3, "max_ticks": 10, "seed": 42},
        )
    assert response.status_code in (200, 202)


@pytest.mark.asyncio
async def test_simulate_returns_summary(app):
    """Simulate endpoint should return tick count and agent data."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/simulate",
            json={"num_agents": 2, "max_ticks": 5, "seed": 1},
        )
    data = response.json()
    assert "ticks_completed" in data
    assert "agents_alive" in data
    assert data["ticks_completed"] <= 5


@pytest.mark.asyncio
async def test_simulate_with_architecture(app):
    """Should accept architecture parameter."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/simulate",
            json={"num_agents": 2, "max_ticks": 5, "seed": 1, "default_architecture": "cautious"},
        )
    assert response.status_code == 200
