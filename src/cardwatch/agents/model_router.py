"""Cloud-agnostic strategic model routing across FAST (Flash), PRO (Pro), and VISION tiers."""

from __future__ import annotations

from enum import Enum
from typing import Any

from google.adk.models.google_llm import Gemini
from google.genai import types

from cardwatch.config.settings import CardWatchSettings


class ModelTier(str, Enum):
    """Task-complexity routing tiers for cost/latency vs. reasoning quality tradeoffs."""

    FAST = "fast"  # High-volume scanning, risk classification, tool dispatch
    PRO = "pro"  # Multi-signal alert ranking, discrepancy arbitration
    VISION = "vision"  # Multimodal slab & card-image verification


class ModelRouter:
    """Resolves ADK model instances for `google_ai`, `vertexai`, or `litellm` without mutating os.environ."""

    def __init__(self, settings: CardWatchSettings | None = None) -> None:
        self._settings = settings or CardWatchSettings()
        self._retry_options = types.HttpRetryOptions(
            attempts=5,
            exp_base=2,
            initial_delay=1,
            http_status_codes=[429, 500, 503, 504],
        )

    def _model_name_for(self, tier: ModelTier) -> str:
        if tier == ModelTier.PRO:
            return self._settings.pro_model
        if tier == ModelTier.VISION:
            return self._settings.vision_model
        return self._settings.fast_model

    def describe_route(self, tier: ModelTier) -> dict[str, str]:
        """Return a serializable summary of the active backend and model for a tier."""
        return {
            "tier": tier.value,
            "backend": self._settings.model_backend,
            "model_name": self._model_name_for(tier),
        }

    def get_model(self, tier: ModelTier) -> Any:
        """Build an ADK-compatible model object via explicit `client_kwargs` (no global env mutation)."""
        model_name = self._model_name_for(tier)
        backend = self._settings.model_backend

        if backend == "litellm":
            from google.adk.models.lite_llm import LiteLlm

            return LiteLlm(model=model_name)

        client_kwargs: dict[str, Any] = {}
        if backend == "vertexai":
            client_kwargs["vertexai"] = True
            if self._settings.google_cloud_project:
                client_kwargs["project"] = self._settings.google_cloud_project
            if self._settings.google_cloud_location:
                client_kwargs["location"] = self._settings.google_cloud_location
        else:
            api_key = self._settings.gemini_api_key.get_secret_value()
            if api_key:
                client_kwargs["api_key"] = api_key

        return Gemini(
            model=model_name,
            retry_options=self._retry_options,
            client_kwargs=client_kwargs or None,
        )
