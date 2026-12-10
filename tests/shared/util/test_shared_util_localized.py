"""
Tests for the localized utilities, including the addon domain patch.
"""

import gettext as gettext_module
from pathlib import Path

import pytest

from rayforge.shared.util.localized import register_addon_domain
from rayforge.shared.util.po_compiler import write_mo_file

_HEADER = "Content-Type: text/plain; charset=UTF-8\n"


def _build_addon_locale(
    tmp_path: Path, entries: list[tuple[str, str, str]]
) -> Path:
    """Write a fake addon locale tree containing a single domain.

    Args:
        tmp_path: pytest fixture tmp dir.
        entries: List of (msgctxt, msgid, msgstr) tuples to compile into
            the .mo. An empty msgctxt marks an entry without context.

    Returns:
        Path to the locale directory to pass to register_addon_domain.
    """
    locale_dir = tmp_path / "locale"
    mo_path = locale_dir / "en" / "LC_MESSAGES" / "fakeaddon.mo"
    write_mo_file(mo_path, entries)
    return locale_dir


@pytest.fixture
def isolated_gettext():
    """Reset gettext.gettext and the addon domain chain around each test.

    register_addon_domain patches the global ``gettext.gettext`` and
    appends to a process-wide chain of addon translators. Other tests
    in the suite (e.g. laser_essentials' session conftest) may have
    already mutated that state, so each test here starts from a clean
    slate and restores whatever was there before on exit.
    """
    import rayforge.shared.util.localized as mod

    saved_gettext = gettext_module.gettext
    saved_pgettext = gettext_module.pgettext
    saved_translators = list(mod._chain._translators)
    saved_original = mod._chain._original
    saved_original_pgettext = mod._chain._original_pgettext

    # Determine the truly-unpatched gettext.gettext: prefer the captured
    # original (only set once we've installed at least once); otherwise
    # the current gettext.gettext *is* the original.
    pristine = saved_original if saved_original is not None else saved_gettext
    pristine_pgettext = (
        saved_original_pgettext
        if saved_original_pgettext is not None
        else saved_pgettext
    )

    # Reset to a clean slate for the test body.
    gettext_module.gettext = pristine
    gettext_module.pgettext = pristine_pgettext
    mod._chain._translators = []
    mod._chain._original = None
    mod._chain._original_pgettext = None

    try:
        yield
    finally:
        gettext_module.gettext = saved_gettext
        gettext_module.pgettext = saved_pgettext
        mod._chain._translators = saved_translators
        mod._chain._original = saved_original
        mod._chain._original_pgettext = saved_original_pgettext


class TestRegisterAddonDomain:
    """Tests for register_addon_domain."""

    def test_translates_string_from_addon(
        self, tmp_path: Path, isolated_gettext
    ):
        """Addon translations are returned when present."""
        locale_dir = _build_addon_locale(
            tmp_path,
            [("", "", _HEADER), ("", "Hello", "Hola")],
        )
        register_addon_domain("fakeaddon", locale_dir)

        assert gettext_module.gettext("Hello") == "Hola"

    def test_does_not_return_empty_translation(
        self, tmp_path: Path, isolated_gettext
    ):
        """Regression test for issue #315.

        If an addon .mo file accidentally contains empty msgstr entries,
        register_addon_domain must fall back to the original message
        instead of returning an empty string (which would blank UI text).
        """
        locale_dir = _build_addon_locale(
            tmp_path,
            # An entry mapping a string to an empty translation, as a
            # buggy .mo compiler would produce.
            [("", "", _HEADER), ("", "Cancel", "")],
        )
        register_addon_domain("fakeaddon", locale_dir)

        assert gettext_module.gettext("Cancel") == "Cancel"

    def test_falls_back_to_msgid_when_no_translation(
        self, tmp_path: Path, isolated_gettext
    ):
        """Unknown strings fall back to the msgid unchanged."""
        locale_dir = _build_addon_locale(
            tmp_path,
            [("", "", _HEADER), ("", "Hello", "Hola")],
        )
        register_addon_domain("fakeaddon", locale_dir)

        assert gettext_module.gettext("Unknown") == "Unknown"

    def test_translates_contextual_string_from_addon(
        self, tmp_path: Path, isolated_gettext
    ):
        """An addon's msgctxt entry resolves through pgettext.

        The Frame step declares its label under the "step type"
        context so it can be translated differently from the main
        domain's Frame action.
        """
        locale_dir = _build_addon_locale(
            tmp_path,
            [("", "", _HEADER), ("step type", "Frame", "Riquadro")],
        )
        register_addon_domain("fakeaddon", locale_dir)

        assert gettext_module.pgettext("step type", "Frame") == "Riquadro"
        assert gettext_module.pgettext("other", "Frame") == "Frame"
