"""Tests for per-addon unload.

``on_unload`` used to be called through ``plugin_mgr.hook``, which
broadcasts to every registered plugin: disabling one addon tore down
every addon's resources. These pin the corrected behaviour, because it
is a change to an existing hook's semantics.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, Mock

import pytest

from rayforge.core.addon_mgr.addon import (
    Addon,
    AddonAuthor,
    AddonMetadata,
    AddonProvides,
)
from rayforge.core.addon_mgr.addon_manager import AddonManager, _module_in
from rayforge.shared.util.versioning import UnknownVersion


def _metadata(name: str) -> AddonMetadata:
    return AddonMetadata(
        name=name,
        description="",
        version=UnknownVersion,
        depends=[],
        author=AddonAuthor(name="Test", email=""),
        provides=AddonProvides(frontend="frontend"),
    )


@pytest.fixture
def manager():
    with tempfile.TemporaryDirectory() as temp_dir:
        addons_dir = Path(temp_dir) / "addons"
        addons_dir.mkdir(parents=True, exist_ok=True)
        yield AddonManager([addons_dir], addons_dir, Mock(), MagicMock())


def _register_module(module_name: str, directory: Path, calls: list, tag: str):
    """Creates an importable record of a module rooted in *directory*."""
    module = type(sys)(module_name)
    module.__file__ = str(directory / f"{module_name}.py")
    module.on_unload = lambda: calls.append(tag)
    sys.modules[module_name] = module
    return module


def test_module_in_matches_only_its_own_directory(tmp_path):
    inside = Path(tmp_path) / "addon-a"
    inside.mkdir()
    module = _register_module("m_inside", inside, [], "a")
    try:
        assert _module_in(module, str(inside.resolve()))
        assert not _module_in(module, str(Path(tmp_path) / "addon-b"))
    finally:
        sys.modules.pop("m_inside", None)


def test_module_in_rejects_a_module_without_a_file():
    module = type(sys)("no_file")
    assert _module_in(module, "/anything") is False


def test_on_unload_reaches_only_the_disabled_addon(manager, tmp_path):
    """The regression this fix exists for."""
    addon_a_dir = tmp_path / "addon-a"
    addon_b_dir = tmp_path / "addon-b"
    addon_a_dir.mkdir()
    addon_b_dir.mkdir()

    calls: list = []
    _register_module("mod_a", addon_a_dir, calls, "a")
    _register_module("mod_b", addon_b_dir, calls, "b")

    addon_a = Addon(path=addon_a_dir, metadata=_metadata("addon_a"))
    try:
        manager._call_on_unload("addon_a", addon_a)
    finally:
        sys.modules.pop("mod_a", None)
        sys.modules.pop("mod_b", None)

    assert calls == ["a"]


def test_a_failing_on_unload_does_not_stop_the_unload(manager, tmp_path):
    """Cleanup failing must not leave the addon half-unloaded."""
    addon_dir = tmp_path / "addon-boom"
    addon_dir.mkdir()

    module = type(sys)("mod_boom")
    module.__file__ = str(addon_dir / "mod_boom.py")

    def boom():
        raise RuntimeError("cleanup failed")

    module.on_unload = boom
    sys.modules["mod_boom"] = module

    addon = Addon(path=addon_dir, metadata=_metadata("addon_boom"))
    try:
        manager._call_on_unload("addon_boom", addon)
    finally:
        sys.modules.pop("mod_boom", None)


def test_an_addon_without_a_handler_is_fine(manager, tmp_path):
    addon_dir = tmp_path / "addon-quiet"
    addon_dir.mkdir()

    module = type(sys)("mod_quiet")
    module.__file__ = str(addon_dir / "mod_quiet.py")
    sys.modules["mod_quiet"] = module

    addon = Addon(path=addon_dir, metadata=_metadata("addon_quiet"))
    try:
        manager._call_on_unload("addon_quiet", addon)
    finally:
        sys.modules.pop("mod_quiet", None)
