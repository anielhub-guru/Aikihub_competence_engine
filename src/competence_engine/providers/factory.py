"""Construct the single active provider from validated settings."""

from competence_engine.providers.anthropic import AnthropicProvider
from competence_engine.providers.base import LLMProvider
from competence_engine.providers.config import ProviderSettings
from competence_engine.providers.fake import DeterministicFakeProvider
from competence_engine.providers.ollama import OllamaProvider
from competence_engine.providers.openai_compatible import OpenAICompatibleProvider


def create_provider(settings: ProviderSettings) -> LLMProvider:
    """Create one provider without exposing its credentials outside the adapter."""
    if settings.provider == "fake":
        return DeterministicFakeProvider()
    if settings.provider == "ollama":
        return OllamaProvider(
            model=settings.model,
            base_url=settings.base_url,
            timeout=settings.timeout_seconds,
        )
    if settings.provider == "anthropic":
        return AnthropicProvider(
            model=settings.model,
            api_key=_require_key(settings),
            base_url=settings.base_url,
            timeout=settings.timeout_seconds,
        )

    extra_headers: dict[str, str] = {}
    provider_name = "OpenAI-compatible provider"
    supports_json_mode = False
    if settings.provider == "openai":
        provider_name = "OpenAI"
        supports_json_mode = True
    elif settings.provider == "openrouter":
        provider_name = "OpenRouter"
        supports_json_mode = True
        if settings.app_url:
            extra_headers["HTTP-Referer"] = settings.app_url
        if settings.app_name:
            extra_headers["X-Title"] = settings.app_name

    return OpenAICompatibleProvider(
        model=settings.model,
        api_key=_require_key(settings),
        base_url=settings.base_url,
        timeout=settings.timeout_seconds,
        provider_name=provider_name,
        extra_headers=extra_headers,
        supports_json_mode=supports_json_mode,
    )


def _require_key(settings: ProviderSettings) -> str:
    if settings.api_key is None:
        raise ValueError(f"Provider '{settings.provider}' requires an API key.")
    return settings.api_key
