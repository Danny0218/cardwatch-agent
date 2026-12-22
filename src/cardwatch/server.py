"""Minimal FastAPI HTTP server for Cloud Run deployment (Pub/Sub push + HITL resume)."""

from __future__ import annotations

import asyncio
import base64
import binascii
import hmac
import json
import os
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from fastapi import FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, StrictBool, ValidationError

from cardwatch.agents.runner import (
    CardWatchRuntime,
    build_runtime,
    resume_poll_cycle,
    run_all_rules,
    run_poll_cycle,
)
from cardwatch.config.settings import CardWatchSettings, SecretProvider, load_watch_rules
from cardwatch.storage.dedup_store import dispose_shared_engines


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Create a shared CardWatchRuntime (pooling DB/session connections) and close on shutdown."""
    settings = CardWatchSettings()
    runtime = build_runtime(settings)
    app.state.settings = settings
    app.state.runtime = runtime
    app.state.secret_provider = SecretProvider(settings)
    try:
        yield
    finally:
        await runtime.aclose()
        dispose_shared_engines()


api = FastAPI(title="CardWatch Monitor Service", version="0.1.0", lifespan=lifespan)


class PollPayload(BaseModel):
    """Strict payload schema for `/poll` (rejects truthy string `dry_run="false"`)."""

    model_config = ConfigDict(extra="ignore")

    rule_id: str | None = None
    dry_run: StrictBool = False
    action: str | None = None


class ResumeRequest(BaseModel):
    """Payload to resume a paused HITL monitoring invocation.

    `user_id` is intentionally omitted so callers cannot spoof another collector's session scope;
    it is always pinned to `CARDWATCH_DEFAULT_USER_ID` (protected by Cloud Run IAM + `X-Resume-Token`).
    """

    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(..., min_length=1)
    invocation_id: str = Field(..., min_length=1)
    confirmation_call_id: str = Field(..., min_length=1)
    approved: StrictBool
    note: str = ""


def _get_state(request: Request) -> tuple[CardWatchSettings, CardWatchRuntime | None, SecretProvider]:
    rt: CardWatchRuntime | None = getattr(request.app.state, "runtime", None)
    cfg: CardWatchSettings = getattr(request.app.state, "settings", None) or CardWatchSettings()
    sp: SecretProvider = getattr(request.app.state, "secret_provider", None) or SecretProvider(cfg)
    return cfg, rt, sp


async def _authorize_resume(
    x_resume_token: str | None,
    settings: CardWatchSettings,
    secret_provider: SecretProvider,
) -> None:
    """Enforce `X-Resume-Token` verification (separate from Cloud Run IAM `Authorization` header).

    In `production`, fails closed (`401`) if no `CARDWATCH_RESUME_TOKEN` or
    `CARDWATCH_RESUME_TOKEN_SECRET_NAME` is configured, preventing unauthenticated resume calls
    or arbitrary `Authorization` header bypasses.
    """
    expected_token: str | None = None
    if settings.resume_token_secret_name:
        try:
            raw_secret = await asyncio.to_thread(secret_provider.get_secret, settings.resume_token_secret_name)
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Resume auth secret lookup failed: {exc}") from exc
        expected_token = (raw_secret or "").strip() or None
        if not expected_token:
            raise HTTPException(status_code=503, detail="Configured resume auth secret is empty.")
    else:
        raw_token = settings.resume_token.get_secret_value().strip()
        expected_token = raw_token or None

    if expected_token:
        if not x_resume_token:
            raise HTTPException(status_code=401, detail="Missing X-Resume-Token header.")
        if not hmac.compare_digest(x_resume_token.strip(), expected_token):
            raise HTTPException(status_code=403, detail="Invalid X-Resume-Token.")
        return

    if settings.environment == "production":
        raise HTTPException(
            status_code=401,
            detail="Resume endpoint requires configured X-Resume-Token authentication in production.",
        )


@api.get("/healthz")
async def healthz() -> dict[str, str]:
    """Readiness and liveness probe for Cloud Run."""
    return {"status": "ok"}


@api.post("/poll")
async def handle_poll(request: Request, body: dict[str, Any] | None = None) -> dict[str, Any]:
    """Trigger one monitoring cycle from a direct JSON call or Pub/Sub push envelope."""
    raw_payload: Any = body or {}
    if "message" in raw_payload:
        msg = raw_payload["message"]
        if not isinstance(msg, dict) or "data" not in msg:
            raise HTTPException(
                status_code=400, detail="Pub/Sub envelope 'message' must be an object containing 'data'."
            )
        raw_data = msg["data"]
        if not isinstance(raw_data, str):
            raise HTTPException(status_code=400, detail="Pub/Sub message.data must be a base64 string.")
        try:
            decoded = base64.b64decode(raw_data, validate=True).decode("utf-8")
            raw_payload = json.loads(decoded)
        except (binascii.Error, ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise HTTPException(status_code=400, detail=f"Invalid Pub/Sub push payload: {exc}") from exc

    if not isinstance(raw_payload, dict):
        raise HTTPException(status_code=400, detail="Poll payload must be a JSON object.")

    try:
        parsed = PollPayload.model_validate(raw_payload)
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid poll payload: {exc.error_count()} error(s).") from exc

    settings, runtime, _sp = _get_state(request)
    if parsed.rule_id:
        rules = load_watch_rules()
        selected = next((r for r in rules if r.rule_id == parsed.rule_id), None)
        if selected is None:
            raise HTTPException(status_code=404, detail=f"WatchRule '{parsed.rule_id}' not found.")
        return await run_poll_cycle(
            rule=selected,
            user_id=settings.default_user_id,
            settings=settings,
            dry_run_stage1_only=parsed.dry_run,
            runtime=runtime,
        )
    return {
        "results": await run_all_rules(
            user_id=settings.default_user_id,
            settings=settings,
            dry_run_stage1_only=parsed.dry_run,
            runtime=runtime,
        )
    }


@api.post("/resume")
async def handle_resume(
    request: Request,
    req: ResumeRequest,
    x_resume_token: str | None = Header(default=None, alias="X-Resume-Token"),
) -> dict[str, Any]:
    """Resume a paused HITL confirmation for a high-value or unverified listing."""
    settings, runtime, secret_provider = _get_state(request)
    await _authorize_resume(x_resume_token, settings, secret_provider)
    try:
        return await resume_poll_cycle(
            session_id=req.session_id,
            invocation_id=req.invocation_id,
            confirmation_call_id=req.confirmation_call_id,
            approved=req.approved,
            user_id=settings.default_user_id,
            note=req.note,
            settings=settings,
            runtime=runtime,
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


def serve() -> None:
    """Run uvicorn listening on $PORT (default 8080)."""
    import uvicorn

    port = int(os.getenv("PORT", "8080"))
    uvicorn.run(api, host="0.0.0.0", port=port)
