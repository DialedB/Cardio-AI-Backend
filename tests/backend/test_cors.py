"""CORS preflight and origin configuration tests."""

import httpx
import pytest
from pydantic import ValidationError

from backend.config import Settings
from backend.main import create_app


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("origin", "expected_status"),
    [
        ("https://app.example.org", 200),
        ("https://app.example.org.evil.test", 400),
    ],
)
async def test_preflight_checks_configured_origins(
    monkeypatch: pytest.MonkeyPatch, origin: str, expected_status: int
) -> None:
    monkeypatch.setenv("CORS_ORIGINS", '["https://app.example.org"]')
    app = create_app(Settings(APP_ENV="test"))
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.options(
            "/api/query",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Content-Type",
            },
        )

    assert response.status_code == expected_status
    if expected_status == 200:
        assert response.headers["access-control-allow-origin"] == origin
        assert "POST" in response.headers["access-control-allow-methods"].split(", ")
    else:
        assert "access-control-allow-origin" not in response.headers


@pytest.mark.parametrize("environment", ["development", "test", "staging", "production"])
def test_nonlocal_origins_reject_wildcard(environment: str) -> None:
    with pytest.raises(ValidationError, match="CORS_ORIGINS"):
        Settings(APP_ENV=environment, CORS_ORIGINS=["https://app.example.org", "*"])


def test_local_origins_allow_wildcard() -> None:
    assert Settings(APP_ENV="local", CORS_ORIGINS=["*"]).cors_origins == ["*"]
