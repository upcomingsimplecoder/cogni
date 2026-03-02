"""Security tests for API authentication, rate limiting, and CORS validation."""

from __future__ import annotations

import pytest


class TestCORSOriginValidation:
    """Test the _validate_cors_origins helper."""

    def test_valid_origins_accepted(self):
        from cogniarch.api.app import _validate_cors_origins

        result = _validate_cors_origins("http://localhost:3000,https://example.com")
        assert "http://localhost:3000" in result
        assert "https://example.com" in result

    def test_invalid_origins_skipped(self):
        from cogniarch.api.app import _validate_cors_origins

        result = _validate_cors_origins("not-a-url,http://valid.com,also-bad")
        assert result == ["http://valid.com"]

    def test_empty_string_uses_defaults(self):
        from cogniarch.api.app import _validate_cors_origins

        result = _validate_cors_origins("")
        assert len(result) == 4  # localhost defaults

    def test_whitespace_stripped(self):
        from cogniarch.api.app import _validate_cors_origins

        result = _validate_cors_origins("  http://a.com , http://b.com  ")
        assert result == ["http://a.com", "http://b.com"]

    def test_all_invalid_uses_defaults(self):
        from cogniarch.api.app import _validate_cors_origins

        result = _validate_cors_origins("bad,worse,nope")
        assert len(result) == 4  # localhost defaults


class TestRateLimiting:
    """Test rate limiting middleware."""

    def test_rate_limit_enforced(self):
        from cogniarch.api.app import RateLimitMiddleware

        limiter = RateLimitMiddleware(app=None, requests_per_minute=3)
        assert not limiter._is_rate_limited("test-ip")
        assert not limiter._is_rate_limited("test-ip")
        assert not limiter._is_rate_limited("test-ip")
        assert limiter._is_rate_limited("test-ip")  # 4th request blocked

    def test_different_ips_independent(self):
        from cogniarch.api.app import RateLimitMiddleware

        limiter = RateLimitMiddleware(app=None, requests_per_minute=2)
        assert not limiter._is_rate_limited("ip-a")
        assert not limiter._is_rate_limited("ip-a")
        assert limiter._is_rate_limited("ip-a")
        assert not limiter._is_rate_limited("ip-b")  # Different IP, not limited

    def test_stale_ip_cleanup(self):
        from cogniarch.api.app import RateLimitMiddleware

        limiter = RateLimitMiddleware(app=None, requests_per_minute=100)
        # Simulate many stale IPs
        for i in range(10_001):
            limiter._requests[f"ip-{i}"] = [0.0]  # All stale timestamps
        # Next call should trigger cleanup
        limiter._is_rate_limited("cleanup-trigger")
        assert len(limiter._requests) < 10_001


class TestAPIKeyTimingSafety:
    """Test that API key comparison uses constant-time comparison."""

    def test_hmac_compare_digest_used(self):
        """Verify the code uses hmac.compare_digest, not ==."""
        import inspect

        from cogniarch.api.app import APIKeyMiddleware

        source = inspect.getsource(APIKeyMiddleware)
        assert "hmac.compare_digest" in source, (
            "API key comparison must use hmac.compare_digest for timing safety"
        )


class TestInputValidation:
    """Test Pydantic model validation bounds."""

    def test_negative_replicates_rejected(self):
        from pydantic import ValidationError

        from cogniarch.api.models import ExperimentRequest

        with pytest.raises(ValidationError):
            ExperimentRequest(
                name="test",
                conditions=[{"name": "c1", "overrides": {}}],
                replicates=-1,
            )

    def test_excessive_replicates_rejected(self):
        from pydantic import ValidationError

        from cogniarch.api.models import ExperimentRequest

        with pytest.raises(ValidationError):
            ExperimentRequest(
                name="test",
                conditions=[{"name": "c1", "overrides": {}}],
                replicates=101,
            )

    def test_valid_request_accepted(self):
        from cogniarch.api.models import ExperimentRequest

        req = ExperimentRequest(
            name="test",
            conditions=[{"name": "c1", "overrides": {}}],
            replicates=5,
        )
        assert req.replicates == 5

    def test_yaml_content_size_limit(self):
        from pydantic import ValidationError

        from cogniarch.api.models import YamlExperimentRequest

        with pytest.raises(ValidationError):
            YamlExperimentRequest(yaml_content="x" * 1_048_577)

    def test_overrides_key_limit(self):
        from pydantic import ValidationError

        from cogniarch.api.models import ExperimentConditionModel

        with pytest.raises(ValidationError):
            ExperimentConditionModel(
                name="test",
                overrides={f"key_{i}": i for i in range(51)},
            )

    def test_empty_conditions_rejected(self):
        from pydantic import ValidationError

        from cogniarch.api.models import ExperimentRequest

        with pytest.raises(ValidationError):
            ExperimentRequest(
                name="test",
                conditions=[],
            )

    def test_empty_name_rejected(self):
        from pydantic import ValidationError

        from cogniarch.api.models import ExperimentRequest

        with pytest.raises(ValidationError):
            ExperimentRequest(
                name="",
                conditions=[{"name": "c1", "overrides": {}}],
            )
