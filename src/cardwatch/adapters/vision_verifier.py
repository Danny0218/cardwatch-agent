"""SSRF- and path-traversal-hardened multimodal card-image verification adapter."""

from __future__ import annotations

import asyncio
import base64
import ipaddress
import json
import socket
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

import httpx

from cardwatch.config.settings import PROJECT_ROOT, CardWatchSettings

ALLOWED_FIXTURES_DIR = (PROJECT_ROOT / "tests" / "fixtures").resolve()
MAX_IMAGE_BYTES = 5 * 1024 * 1024  # 5 MB streaming ceiling


class ImageSecurityError(Exception):
    """Raised when an untrusted URI violates SSRF or local path-traversal policies.

    Inherits directly from `Exception` (not `ValueError`) so IP-parsing `except ValueError`
    blocks can never accidentally swallow a security block.
    """


_NAT64_WELL_KNOWN = ipaddress.IPv6Network("64:ff9b::/96")
_NAT64_LOCAL = ipaddress.IPv6Network("64:ff9b:1::/48")


def _is_forbidden_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True for any non-global, multicast, reserved, unspecified, or IPv4-embedded private IP."""
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None and _is_forbidden_ip(ip.ipv4_mapped):
            return True
        if ip.sixtofour is not None and _is_forbidden_ip(ip.sixtofour):
            return True
        if ip.teredo is not None:
            server_ip, client_ip = ip.teredo
            if _is_forbidden_ip(server_ip) or _is_forbidden_ip(client_ip):
                return True
        if ip in _NAT64_WELL_KNOWN:
            embedded = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
            if _is_forbidden_ip(embedded):
                return True
        if ip in _NAT64_LOCAL:
            return True
    return (not ip.is_global) or ip.is_multicast or ip.is_reserved or ip.is_unspecified


def validate_public_https_syntax(url: str) -> tuple[str, str, bool]:
    """Validate HTTPS scheme, forbidden hostnames, and IP literals WITHOUT performing DNS lookup.

    Returns `(raw_url, normalized_host, is_ip_literal)`.
    """
    raw = url.strip()
    parsed = urlparse(raw)
    if parsed.scheme != "https":
        raise ImageSecurityError("Only HTTPS remote URLs are permitted.")
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host or host in {"localhost", "metadata.google.internal"}:
        raise ImageSecurityError(f"Forbidden remote host: '{host}'.")

    parsed_ip: ipaddress.IPv4Address | ipaddress.IPv6Address | None = None
    try:
        parsed_ip = ipaddress.ip_address(host)
    except ValueError:
        parsed_ip = None

    if parsed_ip is not None:
        if _is_forbidden_ip(parsed_ip):
            raise ImageSecurityError(f"Blocked private/non-global IP host: '{host}'.")
        return raw, host, True
    return raw, host, False


def validate_public_https_url(url: str) -> str:
    """Validate that a remote URL is HTTPS and resolves exclusively to globally routable public IPs.

    Note: In production deployments handling adversarial DNS servers, pair this pre-flight check
    with egress firewalling (e.g. Cloud NAT / VPC egress policy) to prevent DNS-rebinding TOCTOU.
    """
    raw, host, is_ip_literal = validate_public_https_syntax(url)
    if is_ip_literal:
        return raw

    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as exc:
        raise ImageSecurityError(f"Unable to resolve host '{host}'.") from exc

    if not infos:
        raise ImageSecurityError(f"Host '{host}' resolved to no IP addresses.")
    for info in infos:
        resolved_ip = ipaddress.ip_address(str(info[4][0]).split("%", 1)[0])
        if _is_forbidden_ip(resolved_ip):
            raise ImageSecurityError(f"Host '{host}' resolves to forbidden IP '{resolved_ip}'.")
    return raw


def validate_image_uri(
    image_uri: str,
    *,
    allow_local_fixtures: bool,
    fixtures_root: Path = ALLOWED_FIXTURES_DIR,
) -> tuple[str, Path | str]:
    """Validate an untrusted `image_uri` against SSRF and path-traversal attacks.

    Returns:
        `("local", resolved_path)` for whitelisted mock fixture files, or
        `("remote", https_url)` for safe public HTTPS URLs.
    """
    raw = image_uri.strip()
    if not raw:
        raise ImageSecurityError("Empty image URI.")

    parsed = urlparse(raw)
    if parsed.scheme in {"http", "https"}:
        return ("remote", validate_public_https_url(raw))

    if parsed.scheme not in {"", "file"}:
        raise ImageSecurityError(f"Unsupported URI scheme: '{parsed.scheme}'.")

    if not allow_local_fixtures:
        raise ImageSecurityError("Local filesystem image paths are disabled outside CARD_MARKETPLACE_PROVIDER=mock.")
    if raw.startswith("/") or ".." in Path(raw).parts or parsed.scheme == "file":
        raise ImageSecurityError("Absolute or path-traversal image paths are forbidden.")

    candidate = (PROJECT_ROOT / raw).resolve()
    root_resolved = fixtures_root.resolve()
    if not candidate.is_relative_to(root_resolved):
        raise ImageSecurityError("Local image path escapes the whitelisted fixtures directory.")
    if not candidate.is_file():
        raise ImageSecurityError(f"Fixture image does not exist: '{raw}'.")
    return ("local", candidate)


async def load_safe_image_bytes(
    image_uri: str,
    *,
    allow_local_fixtures: bool,
    transport: httpx.AsyncBaseTransport | None = None,
) -> tuple[bytes, str]:
    """Stream-load validated image bytes, aborting immediately on redirects, >5 MB, or non-image MIME."""
    kind, target = await asyncio.to_thread(validate_image_uri, image_uri, allow_local_fixtures=allow_local_fixtures)
    if kind == "local":
        assert isinstance(target, Path)
        size = target.stat().st_size
        if size > MAX_IMAGE_BYTES:
            raise ImageSecurityError("Local image exceeds 5 MB size limit.")
        data = target.read_bytes()
        mime = "image/png" if target.suffix.lower() == ".png" else "image/jpeg"
        return data, mime

    assert isinstance(target, str)
    async with httpx.AsyncClient(timeout=10.0, follow_redirects=False, transport=transport) as client:
        async with client.stream("GET", target) as resp:
            if resp.is_redirect:
                raise ImageSecurityError(f"HTTP redirects are forbidden for untrusted image URLs ({resp.status_code}).")
            resp.raise_for_status()
            content_type = resp.headers.get("content-type", "").split(";")[0].strip().lower()
            if not content_type.startswith("image/"):
                raise ImageSecurityError(f"Remote resource is not an image: '{content_type}'.")
            content_length = resp.headers.get("content-length")
            if content_length and content_length.isdigit() and int(content_length) > MAX_IMAGE_BYTES:
                raise ImageSecurityError("Remote image exceeds 5 MB size limit.")
            chunks: list[bytes] = []
            total = 0
            async for chunk in resp.aiter_bytes(chunk_size=65536):
                total += len(chunk)
                if total > MAX_IMAGE_BYTES:
                    raise ImageSecurityError("Remote image exceeds 5 MB size limit.")
                chunks.append(chunk)
            return b"".join(chunks), content_type


VisionAnalyzerFn = Callable[[Path, str, str], dict[str, Any]]


async def analyze_card_image_multimodal(
    *,
    image_bytes: bytes,
    mime_type: str,
    target_subject: str,
    expected_grade: str,
    settings: CardWatchSettings | None = None,
) -> dict[str, Any]:
    """Run async multimodal vision inspection across `google_ai`, `vertexai`, or `litellm`.

    Uses `client.aio.models.generate_content` (non-blocking) for Gemini backends and
    `litellm.acompletion` with base64 data URI for OpenAI/Anthropic/Ollama multimodal models.
    """
    cfg = settings or CardWatchSettings()
    prompt = (
        "Inspect this trading card image/slab label carefully. "
        f"The buyer is checking whether this card is '{target_subject}' with grade '{expected_grade}'. "
        "Return ONLY valid JSON with keys: "
        '{"detected_subject": string or null, "detected_grade": string or null, '
        '"is_readable": boolean, "confidence": float between 0 and 1}. '
        "Read the exact grade printed on the slab label (e.g., 'PSA 9' vs 'PSA 10') and do not guess."
    )

    if cfg.model_backend == "litellm":
        import litellm  # type: ignore[import-not-found]

        b64 = base64.b64encode(image_bytes).decode("ascii")
        resp = await litellm.acompletion(
            model=cfg.vision_model,
            temperature=0.0,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64}"}},
                    ],
                }
            ],
        )
        text = str(resp.choices[0].message.content or "").strip()
        return json.loads(text)

    from google import genai
    from google.genai import types

    if cfg.model_backend == "vertexai":
        client = genai.Client(
            vertexai=True,
            project=cfg.google_cloud_project,
            location=cfg.google_cloud_location,
        )
    else:
        api_key = cfg.gemini_api_key.get_secret_value()
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not configured for google_ai vision calls.")
        client = genai.Client(api_key=api_key)

    response = await client.aio.models.generate_content(
        model=cfg.vision_model,
        contents=[
            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
            prompt,
        ],
        config=types.GenerateContentConfig(
            temperature=0.0,
            response_mime_type="application/json",
        ),
    )
    text = (response.text or "").strip()
    return json.loads(text)


# Backwards-compatible alias
analyze_card_image_with_gemini = analyze_card_image_multimodal
