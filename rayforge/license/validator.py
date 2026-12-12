import logging
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Thread

from blinker import Signal

from .gumroad_provider import GumroadProvider
from .patreon_provider import PatreonProvider
from .provider import (
    LicenseProvider,
    LicenseResult,
    LicenseStatus,
)
from .shop_provider import ShopProvider

logger = logging.getLogger(__name__)


class LicenseValidator:
    CACHE_DURATION = timedelta(hours=24)

    def __init__(
        self,
        config_dir: Path,
        patreon_client_id: str | None = None,
        external_services_enabled: Callable[[], bool] | None = None,
        shop_url: str | None = None,
    ):
        self._gumroad: GumroadProvider = GumroadProvider(config_dir)
        self._shop: ShopProvider | None = (
            ShopProvider(config_dir, shop_url) if shop_url else None
        )
        self._patreon: PatreonProvider | None = None
        self._cache: dict[str, tuple] = {}
        self._external_services_enabled = external_services_enabled or (
            lambda: True
        )
        self.changed = Signal()

        if patreon_client_id:
            self._patreon = PatreonProvider(config_dir, patreon_client_id)

    @property
    def providers(self) -> dict[str, LicenseProvider]:
        if not self._external_services_enabled():
            return {}
        result: dict[str, LicenseProvider] = {"gumroad": self._gumroad}
        if self._shop:
            result["shop"] = self._shop
        if self._patreon:
            result["patreon"] = self._patreon
        return result

    def validate(self, addon_id: str, license_config: dict) -> LicenseResult:
        if not self._external_services_enabled():
            return LicenseResult(
                status=LicenseStatus.NOT_FOUND,
                message="External addon services are disabled.",
            )

        cached = self._cache.get(addon_id)
        if cached:
            result, timestamp = cached
            if datetime.now(tz=UTC) - timestamp < self.CACHE_DURATION:
                return result

        has_gumroad = license_config.get("product_ids") or license_config.get(
            "product_id"
        )
        has_patreon = license_config.get("patreon_tier_ids")

        # A shop key is checked first. The shop provider returns
        # NOT_FOUND quickly when no key is stored for the product, so
        # existing Gumroad addons keep working unchanged.
        if self._shop and self._shop.is_configured():
            result = self._shop.validate(license_config)
            if result.status == LicenseStatus.VALID:
                self._cache[addon_id] = (result, datetime.now(tz=UTC))
                return result
            # A stored shop key belongs to the shop provider. Do not
            # retry it against Gumroad, which would turn an outage into
            # a misleading "not found".
            if (
                result.status != LicenseStatus.NOT_FOUND
                and self._shop_has_license(license_config)
            ):
                self._cache[addon_id] = (result, datetime.now(tz=UTC))
                return result

        if has_gumroad and self._gumroad.is_configured():
            result = self._gumroad.validate(license_config)
            if result.status == LicenseStatus.VALID:
                self._cache[addon_id] = (result, datetime.now(tz=UTC))
                return result

        if has_patreon and self._patreon and self._patreon.is_configured():
            result = self._patreon.validate(license_config)
            if result.status == LicenseStatus.VALID:
                self._cache[addon_id] = (
                    result,
                    datetime.now(tz=UTC),
                )
                return result

        if has_gumroad and has_patreon:
            message = (
                "License required. Purchase on the Barebaric shop, "
                "Gumroad, or link Patreon account."
            )
        elif has_gumroad and self._shop:
            message = (
                "License required. Purchase on the Barebaric shop or Gumroad."
            )
        elif has_gumroad:
            message = "License required. Purchase on Gumroad."
        elif has_patreon:
            message = "License required. Link your Patreon account."
        else:
            message = "License required."

        result = LicenseResult(status=LicenseStatus.NOT_FOUND, message=message)
        self._cache[addon_id] = (result, datetime.now(tz=UTC))
        return result

    def _shop_has_license(self, license_config: dict) -> bool:
        product_ids = license_config.get("product_ids") or []
        if not product_ids:
            product_id = license_config.get("product_id")
            product_ids = [product_id] if product_id else []

        return any(
            self._shop and self._shop.has_license_for(product_id)
            for product_id in product_ids
        )

    def check_license(
        self, addon_id: str, license_config: dict
    ) -> tuple[bool, str, str]:
        """
        Check if addon requires and has valid license.

        Returns:
            Tuple of (is_allowed, message, purchase_url)
        """
        if not license_config or not license_config.get("required"):
            return True, "", ""

        result = self.validate(addon_id, license_config)
        purchase_url = license_config.get("purchase_url", "")

        if result.status == LicenseStatus.VALID:
            return True, result.message, ""

        return False, result.message, purchase_url

    def invalidate_cache(self, addon_id: str | None = None) -> None:
        if addon_id:
            self._cache.pop(addon_id, None)
        else:
            self._cache.clear()

    def get_provider(self, name: str) -> LicenseProvider | None:
        if not self._external_services_enabled():
            return None
        if name == "gumroad":
            return self._gumroad
        if name == "shop":
            return self._shop
        if name == "patreon":
            return self._patreon
        return None

    def has_gumroad_license_for(self, product_id: str) -> bool:
        return self._gumroad.has_license_for(product_id)

    def has_shop_license_for(self, product_id: str) -> bool:
        return bool(self._shop and self._shop.has_license_for(product_id))

    def add_shop_license(self, product_id: str, license_key: str) -> None:
        if self._shop is None:
            return
        self._shop.add_license(product_id, license_key)
        self.invalidate_cache()
        self.changed.send(self)

    def remove_shop_license(self, product_id: str) -> None:
        if self._shop is None:
            return
        self._shop.remove_license(product_id)
        self.invalidate_cache()
        self.changed.send(self)

    def get_shop_licenses(self) -> dict[str, str]:
        return self._shop.get_licenses() if self._shop else {}

    def add_gumroad_license(self, product_id: str, license_key: str) -> None:
        self._gumroad.add_license(product_id, license_key)
        self.invalidate_cache()
        self.changed.send(self)

    def remove_gumroad_license(self, product_id: str) -> None:
        self._gumroad.remove_license(product_id)
        self.invalidate_cache()
        self.changed.send(self)

    def get_gumroad_licenses(self) -> dict[str, str]:
        return self._gumroad.get_licenses()

    def is_patreon_linked(self) -> bool:
        if not self._external_services_enabled():
            return False
        return self._patreon is not None and self._patreon.is_configured()

    def unlink_patreon(self) -> None:
        if self._patreon:
            self._patreon.unlink()
            self.invalidate_cache()

    def start_patreon_oauth(
        self, on_complete: Callable[[bool, str | None], None]
    ) -> tuple[int, Thread] | None:
        if not self._external_services_enabled():
            return None
        if not self._patreon:
            return None
        return self._patreon.start_oauth_flow(on_complete)

    def get_patreon_oauth_url(self) -> str | None:
        if not self._external_services_enabled():
            return None
        if not self._patreon:
            return None
        return self._patreon.get_oauth_url()
