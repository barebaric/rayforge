# flake8: noqa: E402
import os
import sys
from pathlib import Path

import pytest

if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    pytest.skip(
        "DISPLAY not set on Linux, skipping UI tests. Run with xvfb-run.",
        allow_module_level=True,
    )

import gi

gi.require_version("Gtk", "4.0")
from gi.repository import Gtk

from rayforge import const
from rayforge.ui_gtk import recent_files

pytestmark = pytest.mark.ui

APP_ID = "org.rayforge.rayforge"


class _Application:
    """Minimal stand-in for Adw.Application."""

    def __init__(self, app_id: str | None):
        self._app_id = app_id

    def get_application_id(self) -> str | None:
        return self._app_id


class _RecentManager:
    """Records the entries registered through it."""

    def __init__(self, accepted: bool = True):
        self.entries: list[tuple[str, Gtk.RecentData]] = []
        self._accepted = accepted
        self.removed: list[str] = []
        self.calls: list[str] = []

    def remove_item(self, uri: str) -> None:
        self.calls.append("remove")
        self.removed.append(uri)

    def add_full(self, uri: str, recent_data: Gtk.RecentData) -> bool:
        self.calls.append("add")
        if not self._accepted:
            return False
        self.entries.append((uri, recent_data))
        return True


class _Window:
    """Minimal stand-in for MainWindow."""

    def __init__(self, app_id: str | None = APP_ID):
        self.recent_manager = _RecentManager()
        self._app = _Application(app_id)

    def get_application(self) -> _Application:
        return self._app


def test_registers_the_file_with_the_given_mime_type(tmp_path: Path):
    win = _Window()
    file_path = tmp_path / "drawing.dxf"

    assert recent_files.add_recent_file(win, file_path, "image/vnd.dxf")

    uri, data = win.recent_manager.entries[0]
    assert uri == file_path.resolve().as_uri()
    assert data.display_name == "drawing.dxf"
    assert data.mime_type == "image/vnd.dxf"
    assert data.app_name == APP_ID


def test_project_mime_type_is_not_forced(tmp_path: Path):
    win = _Window()

    recent_files.add_recent_file(win, tmp_path / "a.svg", "image/svg+xml")

    _, data = win.recent_manager.entries[0]
    assert data.mime_type != const.MIME_TYPE_PROJECT
    assert data.mime_type == "image/svg+xml"


def test_app_exec_is_a_launcher_with_a_file_placeholder(tmp_path: Path):
    win = _Window()

    recent_files.add_recent_file(win, tmp_path / "a.svg", "image/svg+xml")

    _, data = win.recent_manager.entries[0]
    assert data.app_exec.endswith(" %f")
    executable = data.app_exec.removesuffix(" %f").strip('"')
    assert Path(executable).exists()


def test_relative_paths_are_resolved(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    win = _Window()

    recent_files.add_recent_file(win, Path("a.svg"), "image/svg+xml")

    uri, _ = win.recent_manager.entries[0]
    assert uri == (tmp_path / "a.svg").resolve().as_uri()


def test_missing_application_id_registers_nothing(tmp_path: Path):
    win = _Window(app_id=None)

    assert not recent_files.add_recent_file(
        win, tmp_path / "a.svg", "image/svg+xml"
    )
    assert not win.recent_manager.entries


def test_rejected_entry_is_reported(tmp_path: Path):
    win = _Window()
    win.recent_manager = _RecentManager(accepted=False)

    assert not recent_files.add_recent_file(
        win, tmp_path / "a.svg", "image/svg+xml"
    )


def test_existing_entry_is_removed_before_it_is_added(tmp_path: Path):
    """
    Re-adding an entry in place keeps its old position, and the chooser
    only shows the newest 50 entries, so it has to be removed first.
    """
    win = _Window()
    file_path = tmp_path / "a.svg"
    uri = file_path.resolve().as_uri()

    recent_files.add_recent_file(win, file_path, "image/svg+xml")

    assert win.recent_manager.removed == [uri]
    assert win.recent_manager.calls == ["remove", "add"]
    assert win.recent_manager.entries[0][0] == uri


def test_missing_application_id_leaves_the_list_untouched(tmp_path: Path):
    win = _Window(app_id=None)

    recent_files.add_recent_file(win, tmp_path / "a.svg", "image/svg+xml")

    assert not win.recent_manager.calls
