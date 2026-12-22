"""CLI and programmatic entrypoint for CardWatch with HITL resume and global OTel wiring."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from dataclasses import dataclass
from typing import Any

from google.adk.apps.app import App
from google.adk.flows.llm_flows.functions import REQUEST_CONFIRMATION_FUNCTION_CALL_NAME
from google.adk.runners import Runner
from google.adk.sessions import BaseSessionService
from google.genai import types

from cardwatch.agents.intake_agent import run_stage1_prefilter
from cardwatch.agents.workflow import build_cardwatch_app, create_session_service
from cardwatch.config.settings import CardWatchSettings, load_watch_rules
from cardwatch.observability.json_logger import get_audit_logger
from cardwatch.observability.pii_redactor import PiiRedactor
from cardwatch.observability.tracing import TracingManager, configure_tracing
from cardwatch.schemas.models import WatchRule
from cardwatch.storage.memory_pipeline import AsyncMemoryPipeline, create_adk_memory_service


def _extract_confirmation_requests(event: Any) -> list[dict[str, Any]]:
    """Extract ADK `adk_request_confirmation` function calls emitted during a HITL pause."""
    found: list[dict[str, Any]] = []
    for fc in getattr(event, "get_function_calls", lambda: [])():
        if getattr(fc, "name", "") == REQUEST_CONFIRMATION_FUNCTION_CALL_NAME:
            found.append(
                {
                    "invocation_id": getattr(event, "invocation_id", None),
                    "confirmation_call_id": getattr(fc, "id", None),
                    "args": getattr(fc, "args", None) or {},
                }
            )
    return found


@dataclass
class CardWatchRuntime:
    """Reusable ADK runtime bundle with explicit graceful async cleanup."""

    settings: CardWatchSettings
    tracing: TracingManager
    memory_pipeline: AsyncMemoryPipeline
    app: App
    session_service: BaseSessionService
    runner: Runner

    async def aclose(self) -> None:
        """Flush pending memory writes and release DB/session connection pools."""
        try:
            await self.memory_pipeline.flush()
        finally:
            self.memory_pipeline.close()
            close_fn = getattr(self.session_service, "close", None)
            if callable(close_fn):
                res = close_fn()
                if asyncio.iscoroutine(res):
                    await res


def build_runtime(cfg: CardWatchSettings) -> CardWatchRuntime:
    """Instantiate a CardWatchRuntime (reuse across requests via FastAPI lifespan)."""
    redactor = PiiRedactor(
        enable_cloud_dlp=cfg.enable_cloud_dlp,
        gcp_project=cfg.google_cloud_project,
    )
    tracing = configure_tracing(
        exporter_mode=cfg.trace_exporter,
        otlp_endpoint=cfg.otlp_endpoint,
        redactor=redactor,
        register_global=True,
    )
    memory_pipeline = AsyncMemoryPipeline(db_path_or_url=cfg.resolved_memory_url, redactor=redactor)
    app = build_cardwatch_app(cfg, memory_pipeline=memory_pipeline)
    session_service = create_session_service(cfg)
    adk_memory_service = create_adk_memory_service(cfg)
    runner = Runner(
        app=app,
        session_service=session_service,
        memory_service=adk_memory_service,
    )
    return CardWatchRuntime(
        settings=cfg,
        tracing=tracing,
        memory_pipeline=memory_pipeline,
        app=app,
        session_service=session_service,
        runner=runner,
    )


async def run_poll_cycle(
    *,
    rule: WatchRule,
    user_id: str | None = None,
    settings: CardWatchSettings | None = None,
    dry_run_stage1_only: bool = False,
    runtime: CardWatchRuntime | None = None,
) -> dict[str, Any]:
    """Execute one monitoring cycle for a single WatchRule with long-lived session ID."""
    cfg = settings or (runtime.settings if runtime is not None else CardWatchSettings())
    resolved_user_id = user_id or cfg.default_user_id
    logger = get_audit_logger()
    session_id = f"monitor-{rule.rule_id}"
    t0 = time.perf_counter()

    if dry_run_stage1_only:
        return await run_stage1_prefilter(rule=rule, settings=cfg, session_id=session_id)

    owns_runtime = runtime is None
    rt = runtime or build_runtime(cfg)
    outputs: list[str] = []
    paused_confirmations: list[dict[str, Any]] = []

    try:
        with rt.tracing.start_span(
            "cardwatch.poll_cycle",
            attributes={"rule_id": rule.rule_id, "session_id": session_id, "category": rule.category},
        ):
            logger.log_intent(
                action="run_poll_cycle",
                agent="CardWatchRunner",
                session_id=session_id,
                details={"rule_id": rule.rule_id, "user_id": resolved_user_id},
            )

            session = await rt.session_service.get_session(
                app_name=rt.app.name, user_id=resolved_user_id, session_id=session_id
            )
            if session is None:
                session = await rt.session_service.create_session(
                    app_name=rt.app.name,
                    user_id=resolved_user_id,
                    session_id=session_id,
                )

            prompt = (
                f"Run trading card monitoring cycle for watch rule '{rule.rule_id}' "
                f"(category='{rule.category}', target='{rule.target_subject}', "
                f"max_price_usd={rule.max_price_usd})."
            )
            try:
                async for event in rt.runner.run_async(
                    user_id=resolved_user_id,
                    session_id=session.id,
                    new_message=types.Content(role="user", parts=[types.Part(text=prompt)]),
                    state_delta={"active_watch_rule": rule.model_dump()},
                ):
                    paused_confirmations.extend(_extract_confirmation_requests(event))
                    if event.content and event.content.parts:
                        for part in event.content.parts:
                            if part.text:
                                outputs.append(part.text)
            finally:
                await rt.memory_pipeline.flush()

            status = "paused_for_hitl" if paused_confirmations else "success"
            logger.log_outcome(
                action="run_poll_cycle",
                agent="CardWatchRunner",
                session_id=session_id,
                status=status,
                latency_ms=(time.perf_counter() - t0) * 1000,
                details={
                    "rule_id": rule.rule_id,
                    "output_chunks": len(outputs),
                    "paused_count": len(paused_confirmations),
                },
            )
    finally:
        if owns_runtime:
            await rt.aclose()

    return {
        "rule_id": rule.rule_id,
        "session_id": session_id,
        "status": status,
        "paused_confirmations": paused_confirmations,
        "outputs": outputs,
    }


async def resume_poll_cycle(
    *,
    session_id: str,
    invocation_id: str,
    confirmation_call_id: str,
    approved: bool,
    user_id: str | None = None,
    note: str = "",
    settings: CardWatchSettings | None = None,
    runtime: CardWatchRuntime | None = None,
) -> dict[str, Any]:
    """Resume a paused HITL invocation with an explicit human approval or rejection decision."""
    cfg = settings or (runtime.settings if runtime is not None else CardWatchSettings())
    resolved_user_id = user_id or cfg.default_user_id
    logger = get_audit_logger()
    t0 = time.perf_counter()
    owns_runtime = runtime is None
    rt = runtime or build_runtime(cfg)

    resume_message = types.Content(
        role="user",
        parts=[
            types.Part(
                function_response=types.FunctionResponse(
                    id=confirmation_call_id,
                    name=REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
                    response={"confirmed": approved, "payload": {"approved": approved, "note": note}},
                )
            )
        ],
    )

    outputs: list[str] = []
    paused_confirmations: list[dict[str, Any]] = []
    try:
        with rt.tracing.start_span(
            "cardwatch.resume_poll_cycle",
            attributes={"session_id": session_id, "invocation_id": invocation_id, "approved": approved},
        ):
            logger.log_intent(
                action="resume_poll_cycle",
                agent="CardWatchRunner",
                session_id=session_id,
                details={
                    "invocation_id": invocation_id,
                    "confirmation_call_id": confirmation_call_id,
                    "approved": approved,
                },
            )
            session = await rt.session_service.get_session(
                app_name=rt.app.name, user_id=resolved_user_id, session_id=session_id
            )
            if session is None:
                raise LookupError(f"Session '{session_id}' not found for user '{resolved_user_id}'.")
            try:
                async for event in rt.runner.run_async(
                    user_id=resolved_user_id,
                    session_id=session_id,
                    invocation_id=invocation_id,
                    new_message=resume_message,
                ):
                    paused_confirmations.extend(_extract_confirmation_requests(event))
                    if event.content and event.content.parts:
                        for part in event.content.parts:
                            if part.text:
                                outputs.append(part.text)
            finally:
                await rt.memory_pipeline.flush()

            status = "paused_for_hitl" if paused_confirmations else "resumed"
            logger.log_outcome(
                action="resume_poll_cycle",
                agent="CardWatchRunner",
                session_id=session_id,
                status=status,
                latency_ms=(time.perf_counter() - t0) * 1000,
                details={
                    "approved": approved,
                    "output_chunks": len(outputs),
                    "paused_count": len(paused_confirmations),
                },
            )
    finally:
        if owns_runtime:
            await rt.aclose()

    return {
        "session_id": session_id,
        "invocation_id": invocation_id,
        "approved": approved,
        "status": status,
        "paused_confirmations": paused_confirmations,
        "outputs": outputs,
    }


async def run_all_rules(
    *,
    user_id: str | None = None,
    settings: CardWatchSettings | None = None,
    dry_run_stage1_only: bool = False,
    runtime: CardWatchRuntime | None = None,
) -> list[dict[str, Any]]:
    """Run one poll cycle across every WatchRule in watch_rules.yaml."""
    cfg = settings or (runtime.settings if runtime is not None else CardWatchSettings())
    owns_runtime = (not dry_run_stage1_only) and runtime is None
    rt = runtime or (None if dry_run_stage1_only else build_runtime(cfg))
    results: list[dict[str, Any]] = []
    try:
        for rule in load_watch_rules():
            results.append(
                await run_poll_cycle(
                    rule=rule,
                    user_id=user_id,
                    settings=cfg,
                    dry_run_stage1_only=dry_run_stage1_only,
                    runtime=rt,
                )
            )
    finally:
        if owns_runtime and rt is not None:
            await rt.aclose()
    return results


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `cardwatch`."""
    parser = argparse.ArgumentParser(description="CardWatch — Trading Card Category Monitor Agent")
    parser.add_argument("--rule-id", default="", help="Specific WatchRule ID to poll (default: first).")
    parser.add_argument("--all", action="store_true", help="Poll all WatchRules in watch_rules.yaml.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Execute zero-token Stage 1 pre-filter only (no LLM calls).",
    )
    args = parser.parse_args(argv)

    if args.all:
        result: Any = asyncio.run(run_all_rules(dry_run_stage1_only=args.dry_run))
        sys.stdout.write(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
        return 0

    rules = load_watch_rules()
    selected = (
        next((r for r in rules if r.rule_id == args.rule_id), None) if args.rule_id else (rules[0] if rules else None)
    )
    if selected is None:
        sys.stderr.write(json.dumps({"status": "error", "message": "WatchRule not found."}) + "\n")
        return 1

    result = asyncio.run(run_poll_cycle(rule=selected, dry_run_stage1_only=args.dry_run))
    sys.stdout.write(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
