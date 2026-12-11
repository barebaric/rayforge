"""Tests for the depth map conversion settings."""

from __future__ import annotations

import pytest
from raycloud.services.depthmap.settings import (
    MAX_PROCESS_RES,
    MIN_PROCESS_RES,
    DepthMapSettings,
)


def test_process_res_is_clamped_to_the_supported_range():
    low = DepthMapSettings(process_res=1)
    high = DepthMapSettings(process_res=99999)
    assert low.process_res == MIN_PROCESS_RES
    assert high.process_res == MAX_PROCESS_RES


def test_params_override_the_defaults():
    settings = DepthMapSettings.from_params(
        {
            "process_res": 512,
            "enhance": False,
            "invert": True,
            "clip_limit": 3.5,
        }
    )
    assert settings.process_res == 512
    assert settings.enhance is False
    assert settings.invert is True
    assert settings.clip_limit == pytest.approx(3.5)


def test_params_are_clamped_to_the_supported_range():
    settings = DepthMapSettings.from_params({"process_res": 99999})
    assert settings.process_res == MAX_PROCESS_RES


def test_unknown_params_are_ignored():
    settings = DepthMapSettings.from_params({"unknown": "value"})
    assert settings == DepthMapSettings()
