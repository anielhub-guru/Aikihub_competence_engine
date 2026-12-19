"""Offline configuration and HTTP contract tests for model providers."""

import json

import httpx
import pytest

from competence_engine.packs import get_demonstration_pack
from competence_engine.providers.anthropic import AnthropicProvider
from competence_engine.providers.config import ProviderConfigurationError, ProviderSettings
from competence_engine.providers.errors import ProviderError
from competence_engine.providers.factory import create_provider
from competence_engine.providers.openai_compatible import OpenAICompatibleProvider
from competence_engine.schemas.interview import Turn


def test_defaults_to_local_ollama() -> None:
    settings = ProviderSettings.from_env({})
    assert settings.provider == "ollama"
    assert settings.model == "gemma4:e4b-it-qat"
    assert settings.base_url == "http://localhost:11434"


def test_openrouter_configuration_uses_generic_key_precedence() -> None:
    settings = ProviderSettings.from_env(
        {
            "COMPETENCE_ENGINE_PROVIDER": "openrouter",
            "COMPETENCE_ENGINE_MODEL": "vendor/model",
            "COMPETENCE_ENGINE_API_KEY": "generic-secret",
            "OPENROUTER_API_KEY": "provider-secret",
            "COMPETENCE_ENGINE_APP_URL": "https://example.test",
            "COMPETENCE_ENGINE_APP_NAME": "Competence Engine",
        }
    )
    assert settings.api_key == "generic-secret"
    assert settings.base_url == "https://openrouter.ai/api/v1"
    provider = create_provider(settings)
    assert isinstance(provider, OpenAICompatibleProvider)
    assert provider.extra_headers == {
        "HTTP-Referer": "https://example.test",
        "X-Title": "Competence Engine",
    }


def test_opencode_alias_requires_custom_openai_compatible_configuration() -> None:
    settings = ProviderSettings.from_env(
        {
            "COMPETENCE_ENGINE_PROVIDER": "opencode",
            "COMPETENCE_ENGINE_MODEL": "custom-model",
            "COMPETENCE_ENGINE_API_KEY": "secret",
            "COMPETENCE_ENGINE_BASE_URL": "https://gateway.example.test/v1/",
        }
    )
    assert settings.provider == "openai_compatible"
    assert settings.base_url == "https://gateway.example.test/v1"


def test_missing_cloud_key_error_never_contains_other_environment_values() -> None:
    marker = "must-not-leak"
    with pytest.raises(ProviderConfigurationError) as exc_info:
        ProviderSettings.from_env(
            {
                "COMPETENCE_ENGINE_PROVIDER": "anthropic",
                "COMPETENCE_ENGINE_MODEL": "model-id",
                "UNRELATED_SECRET": marker,
            }
        )
    assert marker not in str(exc_info.value)
    assert "ANTHROPIC_API_KEY" in str(exc_info.value)


@pytest.mark.asyncio
async def test_openai_compatible_extracts_validated_evidence_and_sends_bearer_key() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        content = json.dumps(
            {
                "evidence_items": [
                    {
                        "indicator_id": "ST-01",
                        "quote": "database connections timed out",
                        "explanation": "States the incident context.",
                        "demonstrated": True,
                    }
                ]
            }
        )
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = OpenAICompatibleProvider(
            model="model-id",
            api_key="test-secret",
            base_url="https://provider.example/v1",
            supports_json_mode=True,
            client=client,
        )
        turn = Turn(
            turn_id="turn_1",
            question="Describe the incident.",
            response="Our database connections timed out during peak traffic.",
        )
        result = await provider.extract_evidence(get_demonstration_pack(), [turn], turn)

    assert result.evidence_items[0].source_turn_id == "turn_1"
    assert requests[0].headers["authorization"] == "Bearer test-secret"
    body = json.loads(requests[0].content)
    assert body["response_format"] == {"type": "json_object"}


@pytest.mark.asyncio
async def test_anthropic_uses_messages_contract_for_followup() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={"content": [{"type": "text", "text": "What result did you measure?"}]},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = AnthropicProvider(
            model="model-id",
            api_key="anthropic-secret",
            client=client,
        )
        pack = get_demonstration_pack()
        turn = Turn(turn_id="turn_1", question="What happened?", response="I fixed it.")
        question = await provider.generate_followup(pack, [turn], pack.dimensions[0].indicators[0])

    assert question == "What result did you measure?"
    assert requests[0].url == "https://api.anthropic.com/v1/messages"
    assert requests[0].headers["x-api-key"] == "anthropic-secret"
    assert requests[0].headers["anthropic-version"] == "2023-06-01"
    body = json.loads(requests[0].content)
    assert "system" in body
    assert all(message["role"] != "system" for message in body["messages"])


@pytest.mark.asyncio
async def test_malformed_evidence_gets_one_bounded_repair() -> None:
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        content = "not-json"
        if call_count == 2:
            content = '{"evidence_items": []}'
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = OpenAICompatibleProvider(
            model="model-id",
            api_key="secret",
            base_url="https://provider.example/v1",
            client=client,
        )
        turn = Turn(turn_id="turn_1", question="What happened?", response="A detailed response.")
        result = await provider.extract_evidence(get_demonstration_pack(), [turn], turn)

    assert result.evidence_items == []
    assert call_count == 2


@pytest.mark.asyncio
async def test_authentication_error_is_categorized_and_redacted() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": "echoed-secret"}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = OpenAICompatibleProvider(
            model="model-id",
            api_key="actual-secret",
            base_url="https://provider.example/v1",
            client=client,
        )
        with pytest.raises(ProviderError) as exc_info:
            await provider.generate_followup(
                get_demonstration_pack(),
                [Turn(turn_id="turn_1", question="What happened?", response="Details")],
                get_demonstration_pack().dimensions[0].indicators[0],
            )

    assert exc_info.value.code == "authentication"
    assert "actual-secret" not in str(exc_info.value)
    assert "echoed-secret" not in str(exc_info.value)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status_code", "expected_code"),
    [(429, "rate_limited"), (503, "unavailable")],
)
async def test_provider_http_failures_have_stable_categories(
    status_code: int,
    expected_code: str,
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, json={"error": "unsafe-upstream-body"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = OpenAICompatibleProvider(
            model="model-id",
            api_key="secret",
            base_url="https://provider.example/v1",
            client=client,
        )
        with pytest.raises(ProviderError) as exc_info:
            await provider.generate_followup(
                get_demonstration_pack(),
                [Turn(turn_id="turn_1", question="What happened?", response="Details")],
                get_demonstration_pack().dimensions[0].indicators[0],
            )

    assert exc_info.value.code == expected_code
    assert "unsafe-upstream-body" not in str(exc_info.value)


@pytest.mark.asyncio
async def test_transport_timeout_has_stable_category() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("unsafe request details", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = OpenAICompatibleProvider(
            model="model-id",
            api_key="secret",
            base_url="https://provider.example/v1",
            client=client,
        )
        with pytest.raises(ProviderError) as exc_info:
            await provider.generate_followup(
                get_demonstration_pack(),
                [Turn(turn_id="turn_1", question="What happened?", response="Details")],
                get_demonstration_pack().dimensions[0].indicators[0],
            )

    assert exc_info.value.code == "timeout"
    assert "unsafe request details" not in str(exc_info.value)
