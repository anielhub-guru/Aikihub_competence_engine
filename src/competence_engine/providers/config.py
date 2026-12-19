"""Environment-only configuration for the active model provider."""

import os
from collections.abc import Mapping
from dataclasses import dataclass

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass



class ProviderConfigurationError(ValueError):
    """Raised when provider environment variables are missing or invalid."""


_PROVIDER_ALIASES = {
    "custom": "openai_compatible",
    "opencode": "openai_compatible",
    "openai-compatible": "openai_compatible",
}
_SUPPORTED_PROVIDERS = {
    "anthropic",
    "fake",
    "ollama",
    "openai",
    "openai_compatible",
    "openrouter",
}
_DEFAULT_BASE_URLS = {
    "anthropic": "https://api.anthropic.com/v1",
    "ollama": "http://localhost:11434",
    "openai": "https://api.openai.com/v1",
    "openrouter": "https://openrouter.ai/api/v1",
}
_MODEL_VARIABLES = {
    "anthropic": "ANTHROPIC_MODEL",
    "ollama": "OLLAMA_MODEL",
    "openai": "OPENAI_MODEL",
    "openai_compatible": "OPENAI_COMPATIBLE_MODEL",
    "openrouter": "OPENROUTER_MODEL",
}
_KEY_VARIABLES = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "openai_compatible": "OPENAI_COMPATIBLE_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
}


@dataclass(frozen=True)
class ProviderSettings:
    """Validated settings used to construct exactly one provider."""

    provider: str
    model: str
    base_url: str
    timeout_seconds: float
    api_key: str | None = None
    app_url: str | None = None
    app_name: str | None = None

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "ProviderSettings":
        values = os.environ if env is None else env
        requested_provider = values.get("COMPETENCE_ENGINE_PROVIDER", "ollama").strip().lower()
        provider = _PROVIDER_ALIASES.get(requested_provider, requested_provider)
        if provider not in _SUPPORTED_PROVIDERS:
            choices = ", ".join(sorted(_SUPPORTED_PROVIDERS))
            raise ProviderConfigurationError(
                f"Unsupported COMPETENCE_ENGINE_PROVIDER '{requested_provider}'. Choose: {choices}."
            )

        timeout_seconds = _read_timeout(values)
        if provider == "fake":
            return cls(
                provider=provider,
                model="deterministic",
                base_url="",
                timeout_seconds=timeout_seconds,
            )

        model_variable = _MODEL_VARIABLES[provider]
        model = values.get("COMPETENCE_ENGINE_MODEL", "").strip()
        model = model or values.get(model_variable, "").strip()
        if provider == "ollama" and not model:
            model = "gemma4:e4b-it-qat"
        if not model:
            raise ProviderConfigurationError(
                f"Set COMPETENCE_ENGINE_MODEL or {model_variable} for provider '{provider}'."
            )

        base_url = values.get("COMPETENCE_ENGINE_BASE_URL", "").strip()
        if not base_url:
            provider_url_variable = f"{provider.upper()}_BASE_URL"
            base_url = values.get(provider_url_variable, "").strip()
        base_url = base_url or _DEFAULT_BASE_URLS.get(provider, "")
        if not base_url:
            raise ProviderConfigurationError(
                "Set COMPETENCE_ENGINE_BASE_URL for an OpenAI-compatible provider."
            )

        api_key: str | None = None
        if provider in _KEY_VARIABLES:
            key_variable = _KEY_VARIABLES[provider]
            api_key = values.get("COMPETENCE_ENGINE_API_KEY", "").strip()
            api_key = api_key or values.get(key_variable, "").strip()
            if not api_key:
                raise ProviderConfigurationError(
                    f"Set COMPETENCE_ENGINE_API_KEY or {key_variable} for provider '{provider}'."
                )

        return cls(
            provider=provider,
            model=model,
            base_url=base_url.rstrip("/"),
            timeout_seconds=timeout_seconds,
            api_key=api_key,
            app_url=values.get("COMPETENCE_ENGINE_APP_URL") or None,
            app_name=values.get("COMPETENCE_ENGINE_APP_NAME") or None,
        )


def _read_timeout(values: Mapping[str, str]) -> float:
    raw_timeout = values.get("COMPETENCE_ENGINE_TIMEOUT_SECONDS", "30").strip()
    try:
        timeout = float(raw_timeout)
    except ValueError as error:
        raise ProviderConfigurationError(
            "COMPETENCE_ENGINE_TIMEOUT_SECONDS must be a number."
        ) from error
    if timeout <= 0:
        raise ProviderConfigurationError(
            "COMPETENCE_ENGINE_TIMEOUT_SECONDS must be greater than zero."
        )
    return timeout
