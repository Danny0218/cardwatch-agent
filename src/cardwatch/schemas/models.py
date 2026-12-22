"""Strict Pydantic v2 data contracts for CardWatch tools, agents, and structured outputs."""

from __future__ import annotations

from typing import Literal
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, field_validator

CardCategory = Literal["basketball", "baseball", "pokemon", "tcg_other"]
GradingCompany = Literal["PSA", "BGS", "CGC", "RAW"]
NotifyChannel = Literal["console", "webhook"]
VisualStatus = Literal["verified_match", "mismatch", "unreadable", "no_image", "skipped"]
RiskLevel = Literal["low", "medium", "high"]
AlertPriority = Literal["normal", "high"]
DedupStatus = Literal["notified", "dismissed"]

SUPPORTED_CATEGORIES: tuple[str, ...] = ("basketball", "baseball", "pokemon", "tcg_other")


class WatchRule(BaseModel):
    """Explicit deterministic monitoring rule for a trading card category."""

    model_config = ConfigDict(extra="forbid")

    rule_id: str = Field(..., min_length=1, description="Unique identifier for the watch rule.")
    category: CardCategory = Field(..., description="Marketplace card category to poll.")
    target_subject: str = Field(
        ...,
        min_length=1,
        description="Canonical player or character identity verified semantically and visually.",
    )
    target_set_and_parallel: str = Field(
        ...,
        min_length=1,
        description="Expected card set, year, and parallel description.",
    )
    keywords_exclude: list[str] = Field(
        default_factory=list,
        description="Exclusion phrases that disqualify a listing (e.g., reprint, empty box).",
    )
    grading_companies: list[GradingCompany] = Field(
        default_factory=lambda: ["PSA"],
        min_length=1,
        description="Accepted grading companies or RAW for ungraded cards.",
    )
    min_grade: float | None = Field(
        default=None,
        ge=1.0,
        le=10.0,
        allow_inf_nan=False,
        description="Minimum numeric grade enforced on graded slabs (skipped for RAW).",
    )
    max_price_usd: float = Field(
        ...,
        gt=0.0,
        allow_inf_nan=False,
        description="Hard deterministic budget ceiling in USD.",
    )
    require_visual_verification: bool = Field(
        default=True,
        description="Whether multimodal image verification is required before clean alert dispatch.",
    )
    notify_channel: NotifyChannel = Field(
        default="console",
        description="Target notification delivery channel.",
    )

    def matches_grade(self, grading_company: str, grade: float | None) -> bool:
        """Return True if the listing's grading company and grade satisfy this rule.

        Graded slabs compare `grade >= min_grade`; `RAW` listings are exempt from
        numeric grade comparison when `RAW` is allowed by `grading_companies`.
        """
        company = grading_company.upper()
        if company not in self.grading_companies:
            return False
        if company == "RAW":
            return True
        if self.min_grade is None:
            return True
        if grade is None:
            return False
        return grade >= self.min_grade


class CardListing(BaseModel):
    """Normalized marketplace listing with isolated seller metadata."""

    model_config = ConfigDict(extra="ignore")

    listing_id: str = Field(..., min_length=1)
    category: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    description: str = Field(default="")
    image_uri: str | None = Field(default=None)
    price_usd: float = Field(..., ge=0.0, allow_inf_nan=False)
    grading_company: GradingCompany = Field(default="RAW")
    grade: float | None = Field(default=None, ge=1.0, le=10.0, allow_inf_nan=False)
    seller_id: str = Field(..., min_length=1)
    seller_name: str = Field(
        ...,
        min_length=1,
        description="Explicitly isolated from title to prevent regex/keyword false positives.",
    )
    seller_rating: float = Field(..., ge=0.0, le=5.0, allow_inf_nan=False)
    seller_contact_raw: str | None = Field(
        default=None,
        description="Raw contact field scrubbed immediately at ingestion boundary.",
    )
    listing_url: str = Field(..., min_length=1)
    listed_at_iso: str = Field(..., min_length=1)
    injection_quarantined: bool = Field(
        default=False,
        description="True when untrusted listing text contained quarantined injection directives.",
    )

    @field_validator("listing_url")
    @classmethod
    def _validate_listing_url_scheme(cls, value: str) -> str:
        parsed = urlparse(value.strip())
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("listing_url must use http or https scheme with a valid hostname.")
        return value.strip()


class SemanticMatchResult(BaseModel):
    """Structured LLM semantic disambiguation result for a single listing."""

    model_config = ConfigDict(extra="forbid")

    listing_id: str = Field(..., min_length=1)
    is_target_card: bool
    rejection_reason: str | None = None
    confidence: float = Field(..., ge=0.0, le=1.0, allow_inf_nan=False)


class SemanticMatchBatch(BaseModel):
    """Batch wrapper for semantic disambiguation outputs stored in session state."""

    model_config = ConfigDict(extra="forbid")

    results: list[SemanticMatchResult] = Field(default_factory=list)


class VisualVerificationReport(BaseModel):
    """Structured multimodal card-image verification outcome."""

    model_config = ConfigDict(extra="forbid")

    listing_id: str = Field(..., min_length=1)
    visual_status: VisualStatus
    detected_subject: str | None = None
    detected_grade: str | None = None
    discrepancies: list[str] = Field(default_factory=list)
    confidence: float = Field(..., ge=0.0, le=1.0, allow_inf_nan=False)


class VisualVerificationBatch(BaseModel):
    """Batch wrapper for multimodal verification reports."""

    model_config = ConfigDict(extra="forbid")

    reports: list[VisualVerificationReport] = Field(default_factory=list)


class ListingRiskReport(BaseModel):
    """Structured risk, scam, and indirect prompt-injection assessment."""

    model_config = ConfigDict(extra="forbid")

    listing_id: str = Field(..., min_length=1)
    seller_id: str = Field(default="")
    seller_name: str = Field(default="")
    risk_level: RiskLevel
    prompt_injection_detected: bool
    risk_flags: list[str] = Field(default_factory=list)
    historical_seller_notes: list[str] = Field(default_factory=list)
    sanitized_summary: str = Field(default="")


class ListingRiskBatch(BaseModel):
    """Batch wrapper for listing risk reports."""

    model_config = ConfigDict(extra="forbid")

    reports: list[ListingRiskReport] = Field(default_factory=list)


class NotificationDecision(BaseModel):
    """Final per-listing alert decision generated by AlertDecisionAgent."""

    model_config = ConfigDict(extra="forbid")

    listing_id: str = Field(..., min_length=1)
    rule_id: str = Field(..., min_length=1)
    should_notify: bool
    requires_hitl_approval: bool = False
    priority: AlertPriority = "normal"
    rationale: str = Field(..., min_length=1)


class AlertPlan(BaseModel):
    """Strict output schema for tool-free AlertDecisionAgent."""

    model_config = ConfigDict(extra="forbid")

    rule_id: str = Field(..., min_length=1)
    decisions: list[NotificationDecision] = Field(default_factory=list)
    suppressed_count: int = Field(default=0, ge=0)


class GuidedToolError(BaseModel):
    """Actionable error payload guiding the LLM toward self-recovery instead of crashing."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["error"] = "error"
    error_code: str = Field(..., min_length=1)
    message: str = Field(..., min_length=1)
    recovery_hint: str = Field(..., min_length=1)
