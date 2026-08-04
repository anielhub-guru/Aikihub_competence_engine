"""OpenAI-compatible chat-completions provider."""

from typing import Any

import httpx

from competence_engine.providers.errors import (
    ProviderError,
    map_transport_error,
    raise_for_provider_status,
)
from competence_engine.providers.structured_chat import StructuredChatProvider


class OpenAICompatibleProvider(StructuredChatProvider):
    """OpenAI, OpenRouter, and custom OpenAI-compatible transport."""

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str,
        timeout: float = 30.0,
        provider_name: str = "OpenAI-compatible provider",
        extra_headers: dict[str, str] | None = None,
        supports_json_mode: bool = False,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.provider_name = provider_name
        self.extra_headers = extra_headers or {}
        self.supports_json_mode = supports_json_mode
        self.client = client

    async def _complete(self, messages: list[dict[str, str]], json_mode: bool) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "temperature": 0,
        }
        if json_mode and self.supports_json_mode:
            payload["response_format"] = {"type": "json_object"}
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            **self.extra_headers,
        }
        try:
            if self.client is not None:
                response = await self.client.post(
                    f"{self.base_url}/chat/completions",
                    json=payload,
                    headers=headers,
                    timeout=self.timeout,
                )
            else:
                async with httpx.AsyncClient(timeout=self.timeout) as client:
                    response = await client.post(
                        f"{self.base_url}/chat/completions",
                        json=payload,
                        headers=headers,
                    )
        except httpx.HTTPError as error:
            raise map_transport_error(error, self.provider_name) from error

        raise_for_provider_status(response, self.provider_name)
        try:
            data = response.json()
            if isinstance(data, dict) and "error" in data:
                error_info = data["error"]
                msg = error_info.get("message", str(error_info)) if isinstance(error_info, dict) else str(error_info)
                raise ProviderError("upstream_error", f"{self.provider_name} returned error: {msg}")
            content = data["choices"][0]["message"]["content"]
            if isinstance(content, str):
                return content.strip()
            if isinstance(content, list):
                return "".join(
                    str(part.get("text", ""))
                    for part in content
                    if isinstance(part, dict) and part.get("type") == "text"
                ).strip()
        except ProviderError:
            raise
        except (KeyError, IndexError, TypeError, ValueError) as error:
            raise ProviderError(
                "malformed_response",
                f"{self.provider_name} returned an invalid chat-completions response.",
            ) from error
        raise ProviderError(
            "malformed_response",
            f"{self.provider_name} returned unsupported message content.",
        )
