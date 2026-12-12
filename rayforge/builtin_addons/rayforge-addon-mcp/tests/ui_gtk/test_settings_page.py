"""UI tests: the MCP server settings page."""

from typing import Any, cast

import pytest
from mcp_server import service
from mcp_server.frontend import register_settings_pages
from mcp_server.settings import load_settings
from mcp_server.settings_page import McpSettingsPage

from rayforge.ui_gtk.settings.registry import settings_page_registry
from rayforge.ui_gtk.settings.settings_dialog import SettingsWindow

pytestmark = pytest.mark.ui


def test_the_settings_page_is_contributed(ui_context):
    before = len(settings_page_registry.get_pages())

    register_settings_pages(settings_page_registry)
    register_settings_pages(settings_page_registry)

    pages = settings_page_registry.get_pages()
    assert McpSettingsPage in pages
    assert len(pages) == before + 1


def test_the_page_shows_the_saved_settings(ui_context):
    page = McpSettingsPage()
    try:
        assert page._host_row.get_text() == "127.0.0.1"
        assert page._port_row.get_int_value() == 9877
        assert page._endpoint_label.get_label() == (
            "http://127.0.0.1:9877/mcp"
        )
    finally:
        page.unparent()


def test_saving_persists_and_restarts_the_endpoint(ui_context, monkeypatch):
    restarts = []
    monkeypatch.setattr(service, "restart", lambda: restarts.append(True))
    page = McpSettingsPage()
    try:
        page._host_row.set_text("0.0.0.0")
        page._port_row.set_value(12345)

        page._save()

        saved = load_settings()
        assert saved.bind_address == "0.0.0.0"
        assert saved.port == 12345
        assert restarts == [True]
        assert "12345" in (page._status_row.get_subtitle() or "")
    finally:
        page.unparent()


def test_an_empty_bind_address_is_rejected(ui_context, monkeypatch):
    restarts = []
    monkeypatch.setattr(service, "restart", lambda: restarts.append(True))
    page = McpSettingsPage()
    try:
        page._host_row.set_text("   ")

        page._save()

        assert restarts == []
        assert page._status_row.get_subtitle()
    finally:
        page.unparent()


def test_the_page_appears_in_the_settings_window(ui_context):
    register_settings_pages(settings_page_registry)
    win = SettingsWindow()
    try:
        pages = cast(Any, win.content_stack.get_pages())
        titles = [
            pages.get_item(index).get_title()
            for index in range(pages.get_n_items())
        ]
        assert "MCP Server" in titles
    finally:
        win.destroy()
