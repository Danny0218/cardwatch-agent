"""Active PII & credential redaction middleware (local regex + opt-in Cloud DLP hook)."""

from __future__ import annotations

import re
from typing import Any

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)|\d{2,4})[\s.-]?\d{3,4}[\s.-]?\d{4}(?!\w)")
_CARD_RE = re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b")
_TOKEN_RE = re.compile(r"(?i)\b(?:bearer\s+|sk-|ghp_|AIza)[A-Za-z0-9_\-.]{8,}\b")
_ADDRESS_RE = re.compile(
    r"\b\d{1,5}\s+[A-Z][A-Za-z0-9.\s]{2,30}\s+"
    r"(?:St|Street|Ave|Avenue|Rd|Road|Blvd|Boulevard|Dr|Drive|Ln|Lane)\b(?:,\s*[A-Za-z\s]+(?:,\s*[A-Z]{2})?)?",
)


class PiiRedactor:
    """Scrubs sensitive PII and credentials before logs, traces, sessions, or memory persist."""

    def __init__(self, *, enable_cloud_dlp: bool = False, gcp_project: str = "") -> None:
        self._enable_cloud_dlp = enable_cloud_dlp
        self._gcp_project = gcp_project
        self._dlp_client: object | None = None

    def scrub_text(self, text: str) -> str:
        """Replace emails, phone numbers, card numbers, addresses, and tokens with placeholders."""
        if not text:
            return text
        cleaned = _TOKEN_RE.sub("[REDACTED_TOKEN]", text)
        cleaned = _EMAIL_RE.sub("[REDACTED_EMAIL]", cleaned)
        cleaned = _CARD_RE.sub("[REDACTED_CARD]", cleaned)
        cleaned = _PHONE_RE.sub("[REDACTED_PHONE]", cleaned)
        cleaned = _ADDRESS_RE.sub("[REDACTED_ADDRESS]", cleaned)

        if self._enable_cloud_dlp and self._gcp_project:
            cleaned = self._scrub_with_cloud_dlp(cleaned)
        return cleaned

    def scrub_obj(self, obj: Any) -> Any:
        """Recursively scrub strings (including string dict keys) inside dicts, lists, and tuples."""
        if isinstance(obj, str):
            return self.scrub_text(obj)
        if isinstance(obj, dict):
            return {(self.scrub_text(k) if isinstance(k, str) else k): self.scrub_obj(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self.scrub_obj(item) for item in obj]
        if isinstance(obj, tuple):
            return tuple(self.scrub_obj(item) for item in obj)
        return obj

    def _scrub_with_cloud_dlp(self, text: str) -> str:
        """Optional Google Cloud Sensitive Data Protection (DLP) de-identification hook."""
        try:
            if self._dlp_client is None:
                from google.cloud import dlp_v2  # type: ignore[import-not-found]

                self._dlp_client = dlp_v2.DlpServiceClient()
            parent = f"projects/{self._gcp_project}/locations/global"
            inspect_config = {
                "info_types": [
                    {"name": "EMAIL_ADDRESS"},
                    {"name": "PHONE_NUMBER"},
                    {"name": "CREDIT_CARD_NUMBER"},
                    {"name": "STREET_ADDRESS"},
                ]
            }
            deidentify_config = {
                "info_type_transformations": {
                    "transformations": [{"primitive_transformation": {"replace_with_info_type_config": {}}}]
                }
            }
            response = self._dlp_client.deidentify_content(  # type: ignore[attr-defined]
                request={
                    "parent": parent,
                    "deidentify_config": deidentify_config,
                    "inspect_config": inspect_config,
                    "item": {"value": text},
                }
            )
            return response.item.value
        except Exception:
            # Regex redaction already ran; never emit raw unredacted text if DLP is unavailable.
            return text
