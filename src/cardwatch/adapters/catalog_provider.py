"""Env-configured marketplace catalog providers with full-field adapter-boundary PII scrubbing."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Protocol
from urllib.parse import urlparse

import httpx
from pydantic import ValidationError

from cardwatch.adapters.vision_verifier import (
    ImageSecurityError,
    validate_public_https_syntax,
    validate_public_https_url,
)
from cardwatch.config.settings import CardWatchSettings
from cardwatch.observability.pii_redactor import PiiRedactor
from cardwatch.schemas.models import SUPPORTED_CATEGORIES, CardListing

DEFAULT_MOCK_CATALOG_PATH = Path(__file__).resolve().parent / "mock_catalog.json"
_SCRUBBED_TEXT_FIELDS: tuple[str, ...] = (
    "title",
    "description",
    "seller_name",
    "seller_contact_raw",
)


class CatalogProviderError(Exception):
    """Structured error raised by catalog providers with actionable recovery guidance."""

    def __init__(self, *, error_code: str, message: str, recovery_hint: str) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.message = message
        self.recovery_hint = recovery_hint


class CatalogProvider(Protocol):
    """Minimal protocol for pluggable card marketplace feeds (no deep inheritance)."""

    async def fetch_listings(self, *, category: str) -> list[CardListing]:
        """Fetch and validate listings for the requested category."""
        ...


def _validate_category(category: str) -> str:
    normalized = category.strip().lower()
    if normalized not in SUPPORTED_CATEGORIES:
        raise CatalogProviderError(
            error_code="UNKNOWN_CATEGORY",
            message=f"Unsupported card category '{category}'.",
            recovery_hint=(
                f"Supported categories are: {', '.join(SUPPORTED_CATEGORIES)}. "
                "Retry with one of these valid category names."
            ),
        )
    return normalized


def _parse_and_scrub_listings(
    raw_items: list[dict[str, object]],
    *,
    category: str,
    redactor: PiiRedactor,
) -> list[CardListing]:
    """Validate listings via Pydantic and scrub PII across all untrusted text fields at ingestion."""
    results: list[CardListing] = []
    for idx, raw in enumerate(raw_items):
        if not isinstance(raw, dict):
            raise CatalogProviderError(
                error_code="INVALID_LISTING_SCHEMA",
                message=f"Feed element at index {idx} is not a JSON object.",
                recovery_hint="Verify the marketplace feed returns an array of listing JSON objects.",
            )
        item = dict(raw)
        if str(item.get("category", "")).strip().lower() != category:
            continue
        for field_name in _SCRUBBED_TEXT_FIELDS:
            if isinstance(item.get(field_name), str):
                item[field_name] = redactor.scrub_text(str(item[field_name]))
        try:
            results.append(CardListing.model_validate(item))
        except ValidationError as exc:
            raise CatalogProviderError(
                error_code="INVALID_LISTING_SCHEMA",
                message=(
                    f"Listing '{item.get('listing_id', idx)}' failed schema validation: "
                    f"{exc.error_count()} error(s)."
                ),
                recovery_hint="Inspect the external feed mapping against the CardListing Pydantic schema.",
            ) from exc
    return results


class MockCatalogProvider:
    """Deterministic synthetic catalog provider used for local dev, TDD, and CI."""

    def __init__(
        self,
        catalog_path: Path | None = None,
        redactor: PiiRedactor | None = None,
    ) -> None:
        self._catalog_path = catalog_path or DEFAULT_MOCK_CATALOG_PATH
        self._redactor = redactor or PiiRedactor()

    async def fetch_listings(self, *, category: str) -> list[CardListing]:
        valid_category = _validate_category(category)
        try:
            raw_items = json.loads(self._catalog_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise CatalogProviderError(
                error_code="MOCK_CATALOG_READ_ERROR",
                message=f"Failed to load synthetic catalog: {exc}",
                recovery_hint="Verify src/cardwatch/adapters/mock_catalog.json exists and is valid JSON.",
            ) from exc
        if not isinstance(raw_items, list):
            raise CatalogProviderError(
                error_code="MALFORMED_FEED",
                message="Synthetic catalog root must be a JSON array.",
                recovery_hint="Fix mock_catalog.json so its root is a JSON list.",
            )
        return _parse_and_scrub_listings(raw_items, category=valid_category, redactor=self._redactor)


class HttpJsonCatalogProvider:
    """Fetches public JSON category feeds from an env-configured endpoint (no login required)."""

    def __init__(
        self,
        *,
        base_url: str,
        category_path: str = "/listings",
        timeout_seconds: float = 10.0,
        transport: httpx.AsyncBaseTransport | None = None,
        redactor: PiiRedactor | None = None,
        require_public_https: bool = False,
    ) -> None:
        cleaned = base_url.strip()
        if not cleaned:
            raise CatalogProviderError(
                error_code="MISSING_BASE_URL",
                message="CARD_MARKETPLACE_BASE_URL is required when CARD_MARKETPLACE_PROVIDER=http_json.",
                recovery_hint=(
                    "Set CARD_MARKETPLACE_BASE_URL in your local .env, or set "
                    "CARD_MARKETPLACE_PROVIDER=mock for offline testing."
                ),
            )
        parsed = urlparse(cleaned)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise CatalogProviderError(
                error_code="UNSAFE_BASE_URL",
                message=f"Invalid CARD_MARKETPLACE_BASE_URL: '{cleaned}'.",
                recovery_hint="Provide a valid HTTP(S) base URL (HTTPS required in production).",
            )
        if require_public_https:
            # Non-blocking syntax/scheme/IP-literal check (never skipped for injected transports);
            # DNS resolution runs asynchronously via asyncio.to_thread inside fetch_listings().
            try:
                validate_public_https_syntax(cleaned)
            except ImageSecurityError as exc:
                raise CatalogProviderError(
                    error_code="UNSAFE_BASE_URL",
                    message=str(exc),
                    recovery_hint="In production, CARD_MARKETPLACE_BASE_URL must be a public HTTPS endpoint.",
                ) from exc
        self._base_url = cleaned.rstrip("/")
        self._category_path = "/" + category_path.lstrip("/")
        self._timeout = timeout_seconds
        self._transport = transport
        self._redactor = redactor or PiiRedactor()
        self._require_public_https = require_public_https

    async def fetch_listings(self, *, category: str) -> list[CardListing]:
        valid_category = _validate_category(category)
        if self._require_public_https:
            try:
                await asyncio.to_thread(validate_public_https_url, self._base_url)
            except ImageSecurityError as exc:
                raise CatalogProviderError(
                    error_code="UNSAFE_BASE_URL",
                    message=str(exc),
                    recovery_hint="In production, CARD_MARKETPLACE_BASE_URL must resolve to a public IP.",
                ) from exc
        url = f"{self._base_url}{self._category_path}"
        try:
            async with httpx.AsyncClient(
                timeout=self._timeout,
                transport=self._transport,
                follow_redirects=False,
            ) as client:
                response = await client.get(url, params={"category": valid_category})
                if response.is_redirect:
                    raise CatalogProviderError(
                        error_code="UNSAFE_BASE_URL",
                        message=f"Marketplace feed returned disallowed redirect ({response.status_code}).",
                        recovery_hint="Configure the final marketplace HTTPS URL directly without redirects.",
                    )
                response.raise_for_status()
                payload = response.json()
        except httpx.TimeoutException as exc:
            raise CatalogProviderError(
                error_code="PROVIDER_TIMEOUT",
                message=f"Timed out fetching category '{valid_category}' after {self._timeout}s.",
                recovery_hint="Retry after a brief backoff or increase CARD_MARKETPLACE_TIMEOUT_SECONDS.",
            ) from exc
        except httpx.HTTPError as exc:
            raise CatalogProviderError(
                error_code="PROVIDER_HTTP_ERROR",
                message=f"HTTP error fetching category '{valid_category}': {exc}",
                recovery_hint="Verify CARD_MARKETPLACE_BASE_URL and CARD_MARKETPLACE_CATEGORY_PATH.",
            ) from exc
        except (json.JSONDecodeError, ValueError) as exc:
            raise CatalogProviderError(
                error_code="INVALID_JSON_FEED",
                message=f"Marketplace feed returned invalid JSON: {exc}",
                recovery_hint="Ensure the configured endpoint returns a valid JSON response.",
            ) from exc

        raw_items = payload.get("items", payload) if isinstance(payload, dict) else payload
        if not isinstance(raw_items, list):
            raise CatalogProviderError(
                error_code="MALFORMED_FEED",
                message="Marketplace feed did not return a JSON list of listings.",
                recovery_hint="Ensure the configured endpoint returns a JSON array or {'items': [...]} payload.",
            )
        return _parse_and_scrub_listings(raw_items, category=valid_category, redactor=self._redactor)


def create_catalog_provider(settings: CardWatchSettings | None = None) -> CatalogProvider:
    """Instantiate the configured CatalogProvider from runtime environment settings."""
    cfg = settings or CardWatchSettings()
    redactor = PiiRedactor(
        enable_cloud_dlp=cfg.enable_cloud_dlp,
        gcp_project=cfg.google_cloud_project,
    )
    if cfg.marketplace_provider == "http_json":
        return HttpJsonCatalogProvider(
            base_url=cfg.marketplace_base_url,
            category_path=cfg.marketplace_category_path,
            timeout_seconds=cfg.marketplace_timeout_seconds,
            redactor=redactor,
            require_public_https=(cfg.environment == "production"),
        )
    return MockCatalogProvider(redactor=redactor)
