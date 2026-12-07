"""Tests for addon activation tiers.

A tier lets an addon ship enabled in a free mode and unlock more after a
purchase. These cover the manifest parsing and the resolution rules:
the default tier needs no licence, and the best licensed tier wins.

The tier is a local claim from a local manifest, so nothing here is a
security check. What matters is that it is never mistaken for one: the
server decides what it serves.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from rayforge.core.addon_mgr.addon import (
    Addon,
    AddonAuthor,
    AddonLicense,
    AddonMetadata,
    AddonProvides,
    AddonTier,
)
from rayforge.core.addon_mgr.addon_manager import AddonManager
from rayforge.shared.util.versioning import UnknownVersion


def _license(**kwargs) -> AddonLicense:
    license_config = AddonLicense.from_dict(kwargs)
    assert license_config is not None
    return license_config


def test_a_license_without_tiers_declares_none():
    license_config = _license(name="MIT")
    assert license_config.has_tiers is False
    assert license_config.default_tier is None


def test_tiers_are_parsed_in_order():
    license_config = _license(
        tiers=[
            {"id": "free", "name": "Free"},
            {
                "id": "pro",
                "name": "Pro",
                "purchase_url": "https://example.com/buy",
                "product_ids": ["prod-1"],
                "patreon_tier_ids": ["123"],
            },
        ]
    )
    assert [t.id for t in license_config.tiers] == ["free", "pro"]
    pro = license_config.tiers[1]
    assert pro.purchase_url == "https://example.com/buy"
    assert pro.product_ids == ["prod-1"]
    assert pro.patreon_tier_ids == ["123"]


def test_the_first_tier_is_the_default():
    license_config = _license(
        tiers=[{"id": "free"}, {"id": "pro", "product_id": "p"}]
    )
    assert license_config.default_tier is not None
    assert license_config.default_tier.id == "free"


def test_a_tier_without_an_id_is_dropped():
    """An unnameable tier could never be matched by the addon."""
    license_config = _license(tiers=[{"name": "Nameless"}, {"id": "free"}])
    assert [t.id for t in license_config.tiers] == ["free"]


def test_duplicate_tier_ids_keep_the_first():
    """The default must be unambiguous."""
    license_config = _license(
        tiers=[{"id": "free", "name": "First"}, {"id": "free", "name": "X"}]
    )
    assert len(license_config.tiers) == 1
    assert license_config.tiers[0].name == "First"


def test_a_tier_display_name_falls_back_to_the_id():
    tier = AddonTier(id="pro")
    assert tier.display_name == "pro"


def test_a_tier_round_trips_through_a_dictionary():
    original = AddonTier(
        id="pro",
        name="Pro",
        purchase_url="https://example.com",
        product_ids=["a"],
        patreon_tier_ids=["b"],
    )
    restored = AddonTier.from_dict(original.to_dict())
    assert restored == original


def test_a_tier_produces_a_license_config():
    tier = AddonTier(id="pro", product_id="single", product_ids=["many"])
    config = tier.as_license_config()
    assert config["product_id"] == "single"
    assert config["product_ids"] == ["many"]


def test_an_empty_tier_config_asks_for_nothing():
    """The default tier must not require a licence of any kind."""
    free = AddonTier(id="free")
    config = free.as_license_config()
    assert not any(config.values())


def test_tiers_survive_a_license_round_trip():
    license_config = _license(
        name="MIT", tiers=[{"id": "free"}, {"id": "pro", "product_id": "p"}]
    )
    restored = AddonLicense.from_dict(license_config.to_dict())
    assert restored is not None
    assert [t.id for t in restored.tiers] == ["free", "pro"]


def test_tiers_are_ignored_when_not_a_list():
    license_config = _license(tiers="not-a-list")
    assert license_config.has_tiers is False


@pytest.mark.parametrize("raw", [None, [], {}])
def test_an_empty_tier_config_is_fine(raw):
    license_config = _license(tiers=raw)
    assert license_config.has_tiers is False


class TestUpgradeOffers:
    """Which tier Rayforge would offer, if any.

    The purchase URL lives in the manifest precisely so Rayforge can
    answer this. An empty URL must produce no offer anywhere.
    """

    def _manager(self, tiers, active=""):
        license_config = AddonLicense.from_dict(
            {"name": "MIT", "tiers": tiers}
        )
        metadata = AddonMetadata(
            name="x",
            description="",
            version=UnknownVersion,
            depends=[],
            author=AddonAuthor(name="A", email=""),
            provides=AddonProvides(frontend="f"),
            license=license_config,
        )
        manager = AddonManager(
            [], Path("/nonexistent"), MagicMock(), MagicMock()
        )
        manager.loaded_addons["x"] = Addon(
            path=Path("/nonexistent"), metadata=metadata
        )
        # The active tier is a licence question, tested elsewhere; pin it
        # here so these cases only exercise the offer rule.
        manager.get_active_tier = lambda _n: active  # type: ignore
        return manager

    def test_the_next_purchasable_tier_is_offered(self):
        manager = self._manager(
            [
                {"id": "free"},
                {"id": "pro", "purchase_url": "https://example.com/buy"},
            ]
        )
        offer = manager.get_upgrade_tier("x")
        assert offer is not None
        assert offer.id == "pro"

    def test_an_empty_purchase_url_offers_nothing(self):
        manager = self._manager(
            [{"id": "free"}, {"id": "pro", "purchase_url": ""}]
        )
        assert manager.get_upgrade_tier("x") is None

    def test_holding_the_top_tier_offers_nothing(self):
        manager = self._manager(
            [
                {"id": "free"},
                {"id": "pro", "purchase_url": "https://example.com/buy"},
            ],
            active="pro",
        )
        assert manager.get_upgrade_tier("x") is None

    def test_an_addon_without_tiers_offers_nothing(self):
        manager = self._manager([])
        assert manager.get_upgrade_tier("x") is None

    def test_an_unknown_addon_offers_nothing(self):
        manager = self._manager([])
        assert manager.get_upgrade_tier("missing") is None
