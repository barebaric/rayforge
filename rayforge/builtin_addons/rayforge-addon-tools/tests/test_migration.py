"""Tests for moving the tool library into its addon folder."""

from __future__ import annotations

from tool_library.manager import migrate_legacy_tools


def test_tools_move_from_the_config_root(tmp_path):
    legacy = tmp_path / "config" / "tools"
    legacy.mkdir(parents=True)
    (legacy / "one.yaml").write_text("uid: one\n")
    base = tmp_path / "addon_data" / "rayforge-addon-tools" / "tools"

    migrate_legacy_tools(legacy, base)

    assert (base / "one.yaml").read_text() == "uid: one\n"
    assert not legacy.exists()


def test_existing_tools_are_not_overwritten(tmp_path):
    legacy = tmp_path / "config" / "tools"
    legacy.mkdir(parents=True)
    (legacy / "one.yaml").write_text("old")
    base = tmp_path / "addon_data" / "rayforge-addon-tools" / "tools"
    base.mkdir(parents=True)
    (base / "one.yaml").write_text("new")

    migrate_legacy_tools(legacy, base)

    assert (base / "one.yaml").read_text() == "new"


def test_a_missing_legacy_folder_is_a_no_op(tmp_path):
    base = tmp_path / "addon_data" / "rayforge-addon-tools" / "tools"

    migrate_legacy_tools(tmp_path / "missing", base)

    assert not base.exists()


def test_the_same_folder_is_left_alone(tmp_path):
    folder = tmp_path / "tools"
    folder.mkdir()
    (folder / "one.yaml").write_text("uid: one\n")

    migrate_legacy_tools(folder, folder)

    assert (folder / "one.yaml").exists()
