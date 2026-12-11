"""Tests for local context redaction."""

from __future__ import annotations

from raycloud.services.assistant.context import _redact, _redact_text


def test_secret_config_values_are_redacted():
    cleaned = _redact(
        {
            "machine": "CO2",
            "api_key": "secret",
            "nested": {"license_key": "x", "speed": 100},
        }
    )

    assert cleaned["machine"] == "CO2"
    assert cleaned["api_key"] == "***"
    assert cleaned["nested"]["license_key"] == "***"
    assert cleaned["nested"]["speed"] == 100


def test_github_tokens_are_redacted_from_log_text():
    text = _redact_text("token github_pat_abc123 used")

    assert "github_pat_" not in text
    assert "***" in text
