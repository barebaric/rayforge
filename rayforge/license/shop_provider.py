import json
import logging
import urllib.error
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from ..config import SHOP_LICENSE_URL
from .provider import (
    LicenseProvider,
    LicenseResult,
    LicenseStatus,
    LicenseType,
)

logger = logging.getLogger(__name__)


class ShopProvider(LicenseProvider):
    """Validates a Barebaric shop subscription key.

    The shop returns a Gumroad-shaped purchase object, so the result
    mapping is the same as Gumroad's; only the endpoint differs. There
    is deliberately no test-key bypass here.
    """

    def __init__(self, licenses_dir: Path, url: str | None = None):
        self.api_url = (url or SHOP_LICENSE_URL).strip()
        self.config_file = licenses_dir / "shop.yaml"
        self._licenses: dict[str, str] = {}
        self._cache: dict[str, dict[str, Any]] = {}
        self._load_config()

    @property
    def name(self) -> str:
        return "shop"

    def is_configured(self) -> bool:
        return bool(self.api_url)

    def has_license_for(self, product_id: str) -> bool:
        return product_id in self._licenses

    def add_license(self, product_id: str, license_key: str) -> None:
        if self._licenses.get(product_id) != license_key:
            self._cache.pop(product_id, None)
        self._licenses[product_id] = license_key
        self._save_config()

    def remove_license(self, product_id: str) -> None:
        self._licenses.pop(product_id, None)
        self._cache.pop(product_id, None)
        self._save_config()

    def get_licenses(self) -> dict[str, str]:
        return dict(self._licenses)

    def get_cached_result(self, product_id: str) -> dict | None:
        return self._cache.get(product_id)

    def clear_cache(self, product_id: str | None = None) -> None:
        if product_id:
            self._cache.pop(product_id, None)
        else:
            self._cache.clear()

    def validate_key(self, product_id: str, license_key: str) -> LicenseResult:
        # A direct validation may carry a different key than the stored
        # one; never answer it from the old key's cache entry.
        if self._licenses.get(product_id) != license_key:
            self._cache.pop(product_id, None)
        return self._validate_single(product_id, license_key)

    def validate(self, config: dict) -> LicenseResult:
        product_ids = config.get("product_ids", [])
        if not product_ids:
            product_id = config.get("product_id")
            if product_id:
                product_ids = [product_id]

        if not product_ids:
            return LicenseResult(
                status=LicenseStatus.ERROR,
                message="Missing product_ids in addon config",
            )

        for product_id in product_ids:
            license_key = self._licenses.get(product_id)
            if not license_key:
                continue

            result = self._validate_single(product_id, license_key)
            if result.status == LicenseStatus.VALID:
                return result

        if self._licenses:
            return LicenseResult(
                status=LicenseStatus.INVALID,
                message="No valid license found for this product",
            )

        return LicenseResult(
            status=LicenseStatus.NOT_FOUND,
            message="No license key configured for this product",
        )

    def _validate_single(
        self, product_id: str, license_key: str
    ) -> LicenseResult:
        cached = self._get_valid_cache(product_id)
        if cached:
            return self._cached_to_result(cached)

        if not self.api_url:
            return LicenseResult(
                status=LicenseStatus.NOT_FOUND,
                message="No shop license endpoint configured",
            )

        try:
            data = urllib.parse.urlencode(
                {
                    "product_id": product_id,
                    "license_key": license_key,
                    "increment_uses_count": "false",
                }
            ).encode()

            req = urllib.request.Request(
                self.api_url, data=data, method="POST"
            )
            with urllib.request.urlopen(req, timeout=10) as response:
                result = json.loads(response.read().decode())

            if not result.get("success"):
                return LicenseResult(
                    status=LicenseStatus.INVALID,
                    message=str(
                        result.get("message") or "License key is invalid"
                    ),
                )

            purchase = result.get("purchase", {})

            if purchase.get("refunded"):
                return LicenseResult(
                    status=LicenseStatus.INVALID,
                    message="Purchase was refunded",
                )

            if purchase.get("subscription_cancelled_at"):
                return LicenseResult(
                    status=LicenseStatus.EXPIRED,
                    message="Subscription has been cancelled",
                )

            if purchase.get("subscription_ended_at"):
                return LicenseResult(
                    status=LicenseStatus.EXPIRED,
                    message="Subscription has ended",
                )

            license_type = LicenseType.ONE_TIME
            if purchase.get("subscription_id"):
                license_type = LicenseType.SUBSCRIPTION

            result_obj = LicenseResult(
                status=LicenseStatus.VALID,
                message="License is valid",
                license_type=license_type,
                customer_email=purchase.get("email"),
                last_validated=datetime.now(tz=UTC),
                metadata={
                    "product_id": product_id,
                    "product_name": purchase.get("product_name"),
                    "purchase_date": purchase.get("sale_timestamp"),
                },
            )

            self._cache_result(product_id, result_obj)
            return result_obj

        except urllib.error.HTTPError as e:
            if e.code == 404:
                return LicenseResult(
                    status=LicenseStatus.INVALID,
                    message="License key is invalid",
                )

            cached = self._get_valid_cache(product_id)
            if cached:
                logger.warning("Shop returned HTTP %s; using cache", e.code)
                return self._cached_to_result(cached)

            return LicenseResult(
                status=LicenseStatus.ERROR,
                message=f"Shop returned HTTP {e.code}",
            )
        except urllib.error.URLError as e:
            cached = self._get_valid_cache(product_id)
            if cached:
                logger.warning(
                    "Network error during shop validation, using cache: %s",
                    e.reason,
                )
                return self._cached_to_result(cached)

            return LicenseResult(
                status=LicenseStatus.ERROR,
                message=f"Network error: {e.reason}",
            )
        except (OSError, TimeoutError, ValueError) as e:
            logger.error("Shop validation failed: %s", e)
            return LicenseResult(
                status=LicenseStatus.ERROR,
                message=f"Validation failed: {e!s}",
            )

    def _get_valid_cache(self, product_id: str) -> dict | None:
        cached = self._cache.get(product_id)
        if not cached:
            return None

        try:
            result = self._cached_to_result(cached)
            if result.is_valid_for_offline():
                return cached
        except (ValueError, TypeError):
            pass
        return None

    def _cache_result(self, product_id: str, result: LicenseResult) -> None:
        cache_data = {
            "status": result.status.value,
            "message": result.message,
            "license_type": result.license_type.value,
            "expires_at": result.expires_at.isoformat()
            if result.expires_at
            else None,
            "customer_email": result.customer_email,
            "last_validated": result.last_validated.isoformat()
            if result.last_validated
            else None,
            "metadata": result.metadata,
        }
        self._cache[product_id] = cache_data
        self._save_cache()

    def _cached_to_result(self, cached: dict) -> LicenseResult:
        status = LicenseStatus(cached.get("status"))
        license_type = LicenseType(cached.get("license_type", "unknown"))
        last_validated_str = cached.get("last_validated")
        last_validated = None
        if last_validated_str:
            last_validated = datetime.fromisoformat(last_validated_str)
        expires_at_str = cached.get("expires_at")
        expires_at = None
        if expires_at_str:
            expires_at = datetime.fromisoformat(expires_at_str)
        return LicenseResult(
            status=status,
            message=cached.get("message", ""),
            license_type=license_type,
            expires_at=expires_at,
            customer_email=cached.get("customer_email"),
            last_validated=last_validated,
            metadata=cached.get("metadata", {}),
        )

    def _load_config(self) -> None:
        if self.config_file.exists():
            try:
                with open(self.config_file) as f:
                    data = yaml.safe_load(f) or {}
                    if isinstance(data, dict):
                        self._licenses = data.get("licenses", {})
                        self._cache = data.get("cache", {})
            except (OSError, yaml.YAMLError) as e:
                logger.warning("Failed to load shop license config: %s", e)

    def _save_config(self) -> None:
        self.config_file.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "licenses": self._licenses,
            "cache": self._cache,
        }
        with open(self.config_file, "w") as f:
            yaml.dump(data, f, default_flow_style=False)

    def _save_cache(self) -> None:
        self._save_config()
