"""Usage reporting.

Rayforge reports pageviews rather than custom events, and its analytics
breakdowns group by URL path. So each addon action reports a distinct
``/addons/aicloud/...`` path, which lands as its own row in the Pages
report — no event plumbing needed, and it inherits the user's existing
consent setting and the ``RAYFORGE_NO_USAGE_TRACKING`` kill switch.

The payload deliberately carries no ``name`` field: setting one would
make Umami record a custom event instead of a pageview, and the addon
would vanish from the Pages breakdown.
"""

from __future__ import annotations

import logging

from rayforge.usage import get_usage_tracker

logger = logging.getLogger(__name__)

DEPTH_VIEW_PATH = "/addons/aicloud/depth"
DEPTH_DONE_PATH = "/addons/aicloud/depth-generated"
SETTINGS_PATH = "/addons/aicloud/settings"


def _track(path: str, title: str) -> None:
    try:
        get_usage_tracker().track_page_view(path, title)
    except Exception:
        # Analytics must never break a user action.
        logger.debug("Usage tracking failed for %s", path, exc_info=True)


def track_depth_view() -> None:
    """Reported when the dialog opens."""
    from gettext import gettext as _

    _track(DEPTH_VIEW_PATH, _("AI Depth Map"))


def track_depth_generated(*, enhanced: bool, model: str) -> None:
    """Reported after a successful conversion."""
    from gettext import gettext as _

    del model  # The server reports the model; a path would fragment it.
    suffix = "enhanced" if enhanced else "faithful"
    _track(
        f"{DEPTH_DONE_PATH}/{suffix}",
        _("AI Depth Map Generated"),
    )


def track_settings_view() -> None:
    """Reported when the settings page opens."""
    from gettext import gettext as _

    _track(SETTINGS_PATH, _("AI Depth Settings"))
