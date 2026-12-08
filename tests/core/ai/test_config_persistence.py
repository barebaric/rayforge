"""Tests for AI configuration persistence.

The file holds provider API keys in plaintext, so its permissions are
part of the contract, not a detail: anything that can read it can spend
the user's credit with the provider.
"""

from __future__ import annotations

import sys

import pytest
import yaml

from rayforge.core.ai.ai_service import AIService
from rayforge.core.ai.config import AIConfigManager
from rayforge.core.ai.provider import OPENAI_COMPATIBLE, AIProviderConfig


def _service_with_one_provider() -> AIService:
    service = AIService()
    service.add_provider(
        AIProviderConfig(
            id="p",
            name="P",
            provider_type=OPENAI_COMPATIBLE,
            api_key="secret-key",
            base_url="https://api.example.com/v1",
            default_model="m",
        )
    )
    return service


@pytest.mark.skipif(
    sys.platform == "win32", reason="POSIX permissions are not meaningful"
)
def test_the_config_file_is_owner_only(tmp_path):
    path = tmp_path / "ai.yaml"
    manager = AIConfigManager(path, _service_with_one_provider())
    manager.save()

    mode = path.stat().st_mode & 0o777
    assert mode == 0o600, f"expected 0600, got {oct(mode)}"


def test_the_saved_file_round_trips(tmp_path):
    path = tmp_path / "ai.yaml"
    AIConfigManager(path, _service_with_one_provider()).save()

    data = yaml.safe_load(path.read_text())
    assert data["providers"][0]["api_key"] == "secret-key"

    service = AIService()
    service.load_from_config(data)
    assert list(service.providers) == ["p"]


def test_changing_a_provider_persists(tmp_path):
    path = tmp_path / "ai.yaml"
    service = _service_with_one_provider()
    manager = AIConfigManager(path, service)
    manager.save()

    config = service.get_config("p")
    assert config is not None
    service.update_provider(
        AIProviderConfig(
            id="p",
            name="Renamed",
            provider_type=config.provider_type,
            api_key=config.api_key,
            base_url=config.base_url,
            default_model=config.default_model,
            options={"res": 2048},
        )
    )

    data = yaml.safe_load(path.read_text())
    assert data["providers"][0]["name"] == "Renamed"
    assert data["providers"][0]["options"] == {"res": 2048}
